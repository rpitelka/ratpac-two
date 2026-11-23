#include <Math/Factory.h>
#include <Math/Functor.h>
#include <TMath.h>

#include <RAT/DS/PMTInfo.hh>
#include <RAT/DS/RunStore.hh>
#include <RAT/Log.hh>
#include <RAT/WaveformAnalysisMinuitFit.hh>
#include <algorithm>
#include <cmath>

#include "RAT/DS/DigitPMT.hh"
#include "RAT/DS/WaveformAnalysisResult.hh"
#include "RAT/WaveformUtil.hh"

namespace RAT {

namespace {
// PMTPULSE stores the gaussian width as a piecewise-linear PDF that the waveform generator
// samples by inverse-CDF. MinuitFit starts from one template per PMT, so collapse the PDF to its
// median by inverting the same trapezoidal CDF. The median is better for skewed width distributions.
double PDFMedian(const std::vector<double>& x, const std::vector<double>& prob) {
  if (x.size() != prob.size() || x.size() < 2) {
    RAT::Log::Die(
        "WaveformAnalysisMinuitFit: PMTPULSE width PDF needs at least two matching width and probability points.");
  }

  std::vector<double> cumu(x.size(), 0.0);
  for (size_t i = 0; i + 1 < x.size(); ++i) {
    cumu[i + 1] = cumu[i] + (x[i + 1] - x[i]) * (prob[i] + prob[i + 1]) / 2.0;
  }

  if (cumu.back() <= 0.0) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: PMTPULSE width PDF has non-positive normalization.");
  }

  for (size_t i = 1; i < x.size(); ++i) {
    const double c = cumu[i] / cumu.back();
    if (0.5 <= c) {
      const double c_prev = cumu[i - 1] / cumu.back();
      return (0.5 - c_prev) * (x[i] - x[i - 1]) / (c - c_prev) + x[i - 1];
    }
  }
  return x.back();
}

// Mean square of the widths the generator draws from the same PDF. Inverting the trapezoidal CDF
// spreads each interval's probability uniformly across it.
double PDFMeanSquare(const std::vector<double>& x, const std::vector<double>& prob) {
  double norm = 0.0, moment2 = 0.0;
  for (size_t i = 0; i + 1 < x.size(); ++i) {
    const double p = (x[i + 1] - x[i]) * (prob[i] + prob[i + 1]) / 2.0;
    norm += p;
    moment2 += p * (x[i] * x[i] + x[i] * x[i + 1] + x[i + 1] * x[i + 1]) / 3.0;
  }
  return moment2 / norm;
}

// Parameter layout of a cluster fit: the parameters shared by the cluster, then a
// (time, charge) pair per PE.
constexpr int kBaseline = 0;
constexpr int kWidthScale = 1;
constexpr int kFirstPE = 2;
}  // namespace

void WaveformAnalysisMinuitFit::Configure(const std::string& config_name) {
  debug << "WaveformAnalysisMinuitFit: Configure called with config_name " << config_name << newline;
  try {
    fDigit = DB::Get()->GetLink("DIGITIZER_ANALYSIS", config_name);

    seed_analyzer = fDigit->GetS("seed_analyzer");
    seed_missing_warned = false;

    // Template type configuration
    template_type = fDigit->GetI("template_type");  // 0=lognormal, 1=gaussian

    // Single photoelectron waveform parameters. Both templates' are read, since template_type
    // can be switched afterwards.
    lognormal_scale = fDigit->GetD("lognormal_scale");  // LogNormal 'm' parameter
    lognormal_shape = fDigit->GetD("lognormal_shape");  // LogNormal 'sigma' parameter
    gaussian_width = fDigit->GetD("gaussian_width");    // Gaussian 'sigma' parameter
    width_from_pmtpulse = fDigit->GetZ("width_from_pmtpulse");

    // Fit configuration
    noise_rms = fDigit->GetD("noise_rms");
    time_window = fDigit->GetD("time_window");
    duplicate_spread = fDigit->GetD("duplicate_spread");
    charge_max_factor = fDigit->GetD("charge_max_factor");
    min_charge = fDigit->GetD("min_charge");
    fit_window_pre = fDigit->GetD("fit_window_pre");
    fit_window_post = fDigit->GetD("fit_window_post");
    SetMaxClusterPEs(fDigit->GetI("max_cluster_pes"));

    float_width = fDigit->GetZ("float_width");
    width_scale_min = fDigit->GetD("width_scale_min");
    width_scale_max = fDigit->GetD("width_scale_max");

    float_baseline = fDigit->GetZ("float_baseline");
    baseline_limit = fDigit->GetD("baseline_limit");

    // Minimizer configuration
    minuit_strategy = fDigit->GetI("minuit_strategy");
    minuit_tolerance = fDigit->GetD("minuit_tolerance");
    minuit_max_calls = fDigit->GetI("minuit_max_calls");
  } catch (DBNotFoundError) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: Unable to find analysis parameters.");
  }

  CheckConfig();

  fModelShapeCache.clear();

  fMinimizer.reset(ROOT::Math::Factory::CreateMinimizer("Minuit2", "Migrad"));
  if (!fMinimizer) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: Unable to create the Minuit2 minimizer.");
  }
  ConfigureMinimizer();
}

void WaveformAnalysisMinuitFit::CheckConfig() const {
  if (template_type != 0 && template_type != 1) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: Invalid template_type " + std::to_string(template_type) +
                  ". Must be 0 (lognormal) or 1 (gaussian).");
  }
  if (noise_rms <= 0.0) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: noise_rms must be positive.");
  }
  if (time_window <= 0.0) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: time_window must be positive.");
  }
  if (duplicate_spread < 0.0) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: duplicate_spread must not be negative.");
  }
  if (charge_max_factor <= 0.0) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: charge_max_factor must be positive.");
  }
  if (min_charge < 0.0) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: min_charge must not be negative.");
  }
  if (fit_window_pre < 0.0 || fit_window_post < 0.0) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: fit_window_pre and fit_window_post must not be negative.");
  }
  // Every fit starts from a width scale of 1, so the limits must contain it.
  if (float_width && !(0.0 < width_scale_min && width_scale_min <= 1.0 && 1.0 <= width_scale_max)) {
    RAT::Log::Die(
        "WaveformAnalysisMinuitFit: Width scale limits must satisfy 0 < width_scale_min <= 1 <= "
        "width_scale_max.");
  }
  if (float_baseline && baseline_limit <= 0.0) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: baseline_limit must be positive.");
  }
  if (minuit_strategy < 0 || minuit_strategy > 2) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: minuit_strategy must be 0, 1 or 2.");
  }
  if (minuit_tolerance <= 0.0 || minuit_max_calls <= 0) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: minuit_tolerance and minuit_max_calls must be positive.");
  }
}

void WaveformAnalysisMinuitFit::SetMaxClusterPEs(int value) {
  if (value < 0) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: max_cluster_pes must not be negative.");
  }
  max_cluster_pes = static_cast<size_t>(value);
}

void WaveformAnalysisMinuitFit::ConfigureMinimizer() {
  fMinimizer->SetStrategy(minuit_strategy);
  fMinimizer->SetTolerance(minuit_tolerance);
  fMinimizer->SetMaxFunctionCalls(minuit_max_calls);
  fMinimizer->SetErrorDef(1.0);  // chi-square
  fMinimizer->SetPrintLevel(0);
}

void WaveformAnalysisMinuitFit::SetS(std::string param, std::string value) {
  if (param == "seed_analyzer") {
    seed_analyzer = value;
    seed_missing_warned = false;
  } else {
    WaveformAnalyzerBase::SetS(param, value);
  }
}

// Template parameters feed the fallback shape, which the model shape cache may hold.
void WaveformAnalysisMinuitFit::SetD(std::string param, double value) {
  if (param == "lognormal_scale") {
    lognormal_scale = value;
    fModelShapeCache.clear();
  } else if (param == "lognormal_shape") {
    lognormal_shape = value;
    fModelShapeCache.clear();
  } else if (param == "gaussian_width") {
    gaussian_width = value;
    fModelShapeCache.clear();
  } else if (param == "noise_rms") {
    noise_rms = value;
  } else if (param == "time_window") {
    time_window = value;
  } else if (param == "duplicate_spread") {
    duplicate_spread = value;
  } else if (param == "charge_max_factor") {
    charge_max_factor = value;
  } else if (param == "min_charge") {
    min_charge = value;
  } else if (param == "fit_window_pre") {
    fit_window_pre = value;
  } else if (param == "fit_window_post") {
    fit_window_post = value;
  } else if (param == "width_scale_min") {
    width_scale_min = value;
  } else if (param == "width_scale_max") {
    width_scale_max = value;
  } else if (param == "baseline_limit") {
    baseline_limit = value;
  } else if (param == "minuit_tolerance") {
    minuit_tolerance = value;
    ConfigureMinimizer();
  } else {
    WaveformAnalyzerBase::SetD(param, value);
  }
  CheckConfig();
}

void WaveformAnalysisMinuitFit::SetI(std::string param, int value) {
  if (param == "template_type") {
    template_type = value;
    fModelShapeCache.clear();
  } else if (param == "width_from_pmtpulse") {
    width_from_pmtpulse = (value != 0);
  } else if (param == "max_cluster_pes") {
    SetMaxClusterPEs(value);
  } else if (param == "float_width") {
    float_width = (value != 0);
  } else if (param == "float_baseline") {
    float_baseline = (value != 0);
  } else if (param == "minuit_strategy") {
    minuit_strategy = value;
    ConfigureMinimizer();
  } else if (param == "minuit_max_calls") {
    minuit_max_calls = value;
    ConfigureMinimizer();
  } else {
    WaveformAnalyzerBase::SetI(param, value);
  }
  CheckConfig();
}

WaveformAnalysisMinuitFit::TemplateShape WaveformAnalysisMinuitFit::ConfiguredShape() const {
  // Read the appropriate parameters for the configured template type.
  return (template_type == 0) ? TemplateShape(lognormal_shape, lognormal_scale) : TemplateShape(0.0, gaussian_width);
}

// The template is the waveform generator's pulse shape, so its per-model parameters come from
// the generator's own PMTPULSE table. There 'lognormal_width' and 'lognormal_mean' are the
// template's shape and scale, and the gaussian width is a PDF rather than a single value.
WaveformAnalysisMinuitFit::TemplateShape WaveformAnalysisMinuitFit::ShapeForModel(const std::string& model_name) {
  std::map<std::string, TemplateShape>::const_iterator cached = fModelShapeCache.find(model_name);
  if (cached != fModelShapeCache.end()) {
    return cached->second;
  }

  DBLinkPtr lpulse;
  try {
    lpulse = DB::Get()->GetLink("PMTPULSE", model_name);
    lpulse->GetS("index");
  } catch (DBNotFoundError&) {
    // The generator falls back to the default entry for an unlisted model; match it.
    try {
      lpulse = DB::Get()->GetLink("PMTPULSE", "");
      lpulse->GetS("index");
    } catch (DBNotFoundError&) {
      lpulse = nullptr;
    }
  }

  // Fall back to the configured parameters whenever PMTPULSE cannot describe this model with
  // the template MinuitFit is set up to fit.
  TemplateShape shape = ConfiguredShape();
  double width_mean_square = shape.second * shape.second;
  std::string reason;

  if (!lpulse) {
    reason = "no PMTPULSE entry";
  } else {
    try {
      const std::string pulse_type = lpulse->GetS("pulse_type");
      const std::string pulse_shape = lpulse->GetS("pulse_shape");
      const std::string wanted = (template_type == 0) ? "lognormal" : "gaussian";

      if (pulse_type != "analytic") {
        reason = "PMTPULSE pulse_type is " + pulse_type + ", not analytic";
      } else if (pulse_shape != wanted) {
        reason = "PMTPULSE pulse_shape is " + pulse_shape + ", but MinuitFit fits " + wanted;
      } else if (template_type == 0) {
        shape = TemplateShape(lpulse->GetD("lognormal_width"), lpulse->GetD("lognormal_mean"));
      } else {
        const std::vector<double> width = lpulse->GetDArray("gaussian_width");
        const std::vector<double> width_prob = lpulse->GetDArray("gaussian_width_prob");
        shape.second = PDFMedian(width, width_prob);
        width_mean_square = PDFMeanSquare(width, width_prob);
      }
    } catch (DBNotFoundError&) {
      reason = "PMTPULSE entry is missing template parameters";
    }
  }

  if (reason.empty()) {
    info << "WaveformAnalysisMinuitFit: Template for " << model_name
         << " from PMTPULSE: " << (template_type == 0 ? "lognormal m " : "gaussian sigma ") << shape.second << " ns"
         << newline;
  } else {
    warn << "WaveformAnalysisMinuitFit: " << reason << " for " << model_name
         << ". Using the configured template parameters." << newline;
  }

  fModelShapeCache[model_name] = shape;
  fModelWidthMeanSquareCache[model_name] = width_mean_square;
  return shape;
}

WaveformAnalysisMinuitFit::TemplateShape WaveformAnalysisMinuitFit::ShapeForPMT(int pmtid, double& width_mean_square) {
  DS::Run* run = DS::RunStore::GetCurrentRun();
  const std::string model_name = run->GetPMTInfo()->GetModelNameByID(pmtid);
  TemplateShape shape = ShapeForModel(model_name);
  // The generator scales the lognormal 'm' and the gaussian width per channel, leaving the
  // lognormal 'sigma' alone.
  const double pulse_width_scale = run->GetChannelStatus()->GetPulseWidthScaleByPMTID(pmtid);
  shape.second *= pulse_width_scale;
  width_mean_square = fModelWidthMeanSquareCache.at(model_name) * pulse_width_scale * pulse_width_scale;
  return shape;
}

// The same unit-area pulse RAVEN builds its dictionary from: TMath::LogNormal(lag, sigma, -m, m)
// or TMath::Gaus(lag, 0, sigma, kTRUE), with the lognormal sigma taken from fFitShape.
double WaveformAnalysisMinuitFit::Template(double lag, double scale) const {
  if (template_type == 0) {  // lognormal
    const double sigma = fFitShape.first;
    const double u = lag + scale;
    if (u <= 0.0) {
      return 0.0;
    }
    const double l = std::log(u / scale);
    return std::exp(-l * l / (2.0 * sigma * sigma)) / (u * sigma * std::sqrt(2.0 * TMath::Pi()));
  }

  // gaussian
  const double z = lag / scale;
  return std::exp(-z * z / 2.0) / (scale * std::sqrt(2.0 * TMath::Pi()));
}

void WaveformAnalysisMinuitFit::TemplateDerivatives(double lag, double scale, double value, double& dlag,
                                                    double& dscale) const {
  if (template_type == 0) {  // lognormal
    const double sigma = fFitShape.first;
    const double u = lag + scale;
    if (u <= 0.0) {
      dlag = 0.0;
      dscale = 0.0;
      return;
    }
    const double l = std::log(u / scale);
    dlag = -value * (1.0 + l / (sigma * sigma)) / u;
    dscale = -value * (1.0 / u + l / (sigma * sigma) * (1.0 / u - 1.0 / scale));
    return;
  }

  // gaussian
  const double z = lag / scale;
  dlag = -value * z / scale;
  dscale = value * (z * z - 1.0) / scale;
}

// The templates depend on the PE times and the width scale only, and the minimizer asks for the
// chi-square and its gradient at the same point, and steps the charges and the baseline with the
// times held, so the values of the last point are kept.
void WaveformAnalysisMinuitFit::EvaluateTemplates(const double* x) {
  bool cached = (fFitValuesAt.size() == fFitNPE + 1) && (fFitValuesAt[fFitNPE] == x[kWidthScale]);
  for (size_t k = 0; cached && k < fFitNPE; ++k) {
    cached = (fFitValuesAt[k] == x[kFirstPE + 2 * k]);
  }
  if (cached) {
    return;
  }

  fFitValuesAt.resize(fFitNPE + 1);
  for (size_t k = 0; k < fFitNPE; ++k) {
    fFitValuesAt[k] = x[kFirstPE + 2 * k];
  }
  fFitValuesAt[fFitNPE] = x[kWidthScale];

  const double scale = x[kWidthScale] * fFitShape.second;
  fFitValues.resize(fFitTimes.size() * fFitNPE);
  for (size_t i = 0; i < fFitTimes.size(); ++i) {
    for (size_t k = 0; k < fFitNPE; ++k) {
      fFitValues[i * fFitNPE + k] = Template(fFitTimes[i] - fFitValuesAt[k], scale);
    }
  }
}

// The model is a baseline minus a negative-going template per PE, scaled from charge (pC) to
// voltage (mV) by the termination resistance.
double WaveformAnalysisMinuitFit::Chi2(const double* x) {
  EvaluateTemplates(x);
  double chi2 = 0.0;
  for (size_t i = 0; i < fFitTimes.size(); ++i) {
    double model = x[kBaseline];
    for (size_t k = 0; k < fFitNPE; ++k) {
      const double charge = x[kFirstPE + 2 * k + 1];
      model -= charge * fTermOhms * fFitValues[i * fFitNPE + k];
    }
    const double residual = fFitVolts[i] - model;
    chi2 += residual * residual;
  }
  return chi2 / (noise_rms * noise_rms);
}

void WaveformAnalysisMinuitFit::Chi2Gradient(const double* x, double* grad) {
  EvaluateTemplates(x);
  const double scale = x[kWidthScale] * fFitShape.second;
  std::fill(grad, grad + kFirstPE + 2 * fFitNPE, 0.0);

  double dlag, dscale;
  for (size_t i = 0; i < fFitTimes.size(); ++i) {
    const double* value = &fFitValues[i * fFitNPE];
    double model = x[kBaseline];
    for (size_t k = 0; k < fFitNPE; ++k) {
      model -= x[kFirstPE + 2 * k + 1] * fTermOhms * value[k];
    }
    // d(chi2)/dp = -2 r dm/dp / noise^2 for residual r = v - m
    const double c = -2.0 * (fFitVolts[i] - model) / (noise_rms * noise_rms);
    grad[kBaseline] += c;
    for (size_t k = 0; k < fFitNPE; ++k) {
      const double charge = x[kFirstPE + 2 * k + 1];
      TemplateDerivatives(fFitTimes[i] - x[kFirstPE + 2 * k], scale, value[k], dlag, dscale);
      // The lag falls as the PE time rises, so dm/dtime = +charge * R * dT/dlag.
      grad[kFirstPE + 2 * k] += c * charge * fTermOhms * dlag;
      grad[kFirstPE + 2 * k + 1] -= c * fTermOhms * value[k];
      grad[kWidthScale] -= c * charge * fTermOhms * dscale * fFitShape.second;
    }
  }
}

std::vector<WaveformAnalysisMinuitFit::SeedPE> WaveformAnalysisMinuitFit::ReadSeed(DS::DigitPMT* digitpmt,
                                                                                   double gain_calibration) {
  std::vector<SeedPE> pes;

  const std::vector<std::string> fitters = digitpmt->GetFitterNames();
  if (std::find(fitters.begin(), fitters.end(), seed_analyzer) == fitters.end()) {
    if (!seed_missing_warned) {
      warn << GetAnalyzerName() << ": no result named \"" << seed_analyzer
           << "\" to seed from. Does that analyzer run first in the macro? "
           << "Channels without a seed are left empty." << newline;
      seed_missing_warned = true;
    }
    return pes;
  }
  DS::WaveformAnalysisResult* seed = digitpmt->GetOrCreateWaveformAnalysisResult(seed_analyzer);
  const std::vector<Double_t>& seed_times = seed->getTimes();
  const std::vector<Double_t>& seed_charges = seed->getCharges();

  // AddPE() stored the seed times with the cable offset already subtracted, while the fit
  // works in raw digitizer time, so put the offset back.
  const double time_offset = seed->getTimeOffset();

  // The seed is sorted in time, so repeated times are adjacent. They come from an analyzer
  // splitting one hit into integer PEs, and see identical gradients if they start together, so
  // they only separate when duplicate_spread starts them apart around the shared time.
  size_t i = 0;
  while (i < seed_times.size()) {
    size_t j = i + 1;
    while (j < seed_times.size() && seed_times[j] == seed_times[i]) ++j;
    if (seed_times[i] != WaveformUtil::INVALID) {
      const double seed_time = seed_times[i] + time_offset;
      const size_t n = j - i;
      for (size_t k = 0; k < n; ++k) {
        const double spread = (static_cast<double>(k) - (n - 1) / 2.0) * duplicate_spread;
        const double start_time = std::clamp(seed_time + spread, seed_time - time_window, seed_time + time_window);
        pes.push_back({seed_time, start_time, seed_charges[i + k] * gain_calibration});
      }
    }
    i = j;
  }
  return pes;
}

// Each PE needs the samples within its time window, padded by fit_window_pre/post. PEs whose
// sample ranges overlap are fit together; the seed is sorted, so a cluster closes as soon as a
// PE's range starts beyond it.
std::vector<WaveformAnalysisMinuitFit::Cluster> WaveformAnalysisMinuitFit::BuildClusters(const std::vector<SeedPE>& pes,
                                                                                         int nsamples) const {
  std::vector<Cluster> clusters;
  for (const SeedPE& pe : pes) {
    const int first =
        std::max(0, static_cast<int>(std::ceil((pe.seed_time - time_window - fit_window_pre) / fTimeStep)));
    const int last = std::min(nsamples - 1,
                              static_cast<int>(std::floor((pe.seed_time + time_window + fit_window_post) / fTimeStep)));
    if (clusters.empty() || first > clusters.back().last_sample) {
      clusters.push_back({{}, first, last});
    }
    clusters.back().pes.push_back(pe);
    clusters.back().last_sample = std::max(clusters.back().last_sample, last);
  }
  return clusters;
}

void WaveformAnalysisMinuitFit::FitCluster(const Cluster& cluster, const std::vector<double>& voltWfm,
                                           const TemplateShape& shape, double width_mean_square,
                                           DS::WaveformAnalysisResult* fit_result, double gain_calibration) {
  const size_t npe = cluster.pes.size();
  // Each PE time is confined to its window, cut off at the ends of the trace.
  const double trace_end = (voltWfm.size() - 1) * fTimeStep;
  auto timeLimits = [&](const SeedPE& pe) {
    return std::make_pair(std::clamp(pe.seed_time - time_window, 0.0, trace_end),
                          std::clamp(pe.seed_time + time_window, 0.0, trace_end));
  };
  const int nsamples = cluster.last_sample - cluster.first_sample + 1;
  const int nfree = 2 * npe + (float_width ? 1 : 0) + (float_baseline ? 1 : 0);
  if (npe > max_cluster_pes || nsamples <= nfree) {
    EmitSeed(cluster, fit_result, gain_calibration, -1);
    return;
  }

  fFitTimes.resize(nsamples);
  fFitVolts.resize(nsamples);
  for (int i = 0; i < nsamples; ++i) {
    fFitTimes[i] = (cluster.first_sample + i) * fTimeStep;
    fFitVolts[i] = voltWfm[cluster.first_sample + i];
  }
  fFitShape = shape;
  fFitNPE = npe;
  fFitValuesAt.clear();

  const unsigned int npar = kFirstPE + 2 * npe;
  ROOT::Math::GradFunctor chi2(this, &WaveformAnalysisMinuitFit::Chi2, &WaveformAnalysisMinuitFit::Chi2Gradient, npar);
  fMinimizer->Clear();
  fMinimizer->SetFunction(chi2);

  if (float_baseline) {
    fMinimizer->SetLimitedVariable(kBaseline, "baseline", 0.0, 0.1 * noise_rms, -baseline_limit, baseline_limit);
  } else {
    fMinimizer->SetFixedVariable(kBaseline, "baseline", 0.0);
  }
  if (float_width) {
    fMinimizer->SetLimitedVariable(kWidthScale, "width_scale", 1.0, 0.05, width_scale_min, width_scale_max);
  } else {
    fMinimizer->SetFixedVariable(kWidthScale, "width_scale", 1.0);
  }
  for (size_t k = 0; k < npe; ++k) {
    const SeedPE& pe = cluster.pes[k];
    const std::string id = std::to_string(k);
    const std::pair<double, double> limits = timeLimits(pe);
    if (limits.first < limits.second) {
      fMinimizer->SetLimitedVariable(kFirstPE + 2 * k, "time_" + id,
                                     std::clamp(pe.start_time, limits.first, limits.second), 0.1 * time_window,
                                     limits.first, limits.second);
    } else {
      // A seed outside the trace by more than its window has nowhere to move.
      fMinimizer->SetFixedVariable(kFirstPE + 2 * k, "time_" + id, limits.first);
    }
    // A seed with no positive charge gives no scale for an upper limit.
    if (pe.charge > 0.0) {
      fMinimizer->SetLimitedVariable(kFirstPE + 2 * k + 1, "charge_" + id, pe.charge, 0.1 * pe.charge, 0.0,
                                     charge_max_factor * pe.charge);
    } else {
      fMinimizer->SetLowerLimitedVariable(kFirstPE + 2 * k + 1, "charge_" + id, 0.0, 0.1, 0.0);
    }
  }

  const bool valid = fMinimizer->Minimize();
  const int status = fMinimizer->Status();
  if (!valid || !std::isfinite(fMinimizer->MinValue())) {
    EmitSeed(cluster, fit_result, gain_calibration, status);
    return;
  }

  const double* x = fMinimizer->X();
  const double* errors = fMinimizer->Errors();
  const double chi2ndf = fMinimizer->MinValue() / (nsamples - nfree);
  const double edm = fMinimizer->Edm();
  // A cluster wider than its PEs' own widths is read as PEs arriving spread in time, which for
  // the gaussian template adds in quadrature to them. Each PE's width is drawn from PMTPULSE, so
  // their mean square, not the template's median, is what the fitted width exceeds. The
  // lognormal has no such reading.
  const double fitted_width = x[kWidthScale] * shape.second;
  const double pe_spread = (template_type == 0)
                               ? WaveformUtil::INVALID
                               : std::sqrt(std::max(fitted_width * fitted_width - width_mean_square, 0.0));
  // A time or width scale this close to the edge of its range was stopped by the limit, not by
  // the waveform.
  const double limit_tolerance = 1e-3 * time_window;
  const double width_tolerance = 1e-3 * (width_scale_max - width_scale_min);
  const bool width_at_limit = float_width && (x[kWidthScale] - width_scale_min < width_tolerance ||
                                              width_scale_max - x[kWidthScale] < width_tolerance);
  for (size_t k = 0; k < npe; ++k) {
    const SeedPE& pe = cluster.pes[k];
    const double time = x[kFirstPE + 2 * k];
    // The fit works in the charge the channel measured; a calibrated single PE is the same on every channel.
    const double charge = x[kFirstPE + 2 * k + 1] / gain_calibration;
    // The fit left nothing of this PE: the seed analyzer found more PEs than the waveform holds.
    if (charge < min_charge) {
      continue;
    }
    const std::pair<double, double> limits = timeLimits(pe);
    const bool at_limit = time - limits.first < limit_tolerance || limits.second - time < limit_tolerance;
    fit_result->AddPE(time, charge,
                      {
                          {"chi2ndf", chi2ndf},
                          {"fit_valid", 1.0},
                          {"fit_status", static_cast<double>(status)},
                          {"edm", edm},
                          {"cluster_npe", static_cast<double>(npe)},
                          {"time_error", errors[kFirstPE + 2 * k]},
                          {"charge_error", errors[kFirstPE + 2 * k + 1] / gain_calibration},
                          {"time_shift", time - pe.seed_time},
                          {"width_scale", x[kWidthScale]},
                          {"pe_spread", pe_spread},
                          {"baseline", x[kBaseline]},
                          {"at_limit", at_limit ? 1.0 : 0.0},
                          {"width_at_limit", width_at_limit ? 1.0 : 0.0},
                      });
  }
}

// Unfit PEs sit at their seed times, so their time shift is zero; everything else the fit
// would have measured is invalid.
void WaveformAnalysisMinuitFit::EmitSeed(const Cluster& cluster, DS::WaveformAnalysisResult* fit_result,
                                         double gain_calibration, int fit_status) {
  for (const SeedPE& pe : cluster.pes) {
    fit_result->AddPE(pe.seed_time, pe.charge / gain_calibration,
                      {
                          {"chi2ndf", WaveformUtil::INVALID},
                          {"fit_valid", 0.0},
                          {"fit_status", static_cast<double>(fit_status)},
                          {"edm", WaveformUtil::INVALID},
                          {"cluster_npe", static_cast<double>(cluster.pes.size())},
                          {"time_error", WaveformUtil::INVALID},
                          {"charge_error", WaveformUtil::INVALID},
                          {"time_shift", 0.0},
                          {"width_scale", WaveformUtil::INVALID},
                          {"pe_spread", WaveformUtil::INVALID},
                          {"baseline", WaveformUtil::INVALID},
                          {"at_limit", 0.0},
                          {"width_at_limit", 0.0},
                      });
  }
}

void WaveformAnalysisMinuitFit::DoAnalysis(DS::DigitPMT* digitpmt, const std::vector<UShort_t>& digitWfm) {
  double pedestal = digitpmt->GetPedestal();
  if (pedestal == -9999) {
    RAT::Log::Die("WaveformAnalysisMinuitFit: Pedestal is invalid! Did you run WaveformPrep first?");
  }

  DS::WaveformAnalysisResult* fit_result = digitpmt->GetOrCreateWaveformAnalysisResult(GetAnalyzerName());

  const int pmtid = digitpmt->GetID();
  // Per-PMT gain calibration: the seed charges are calibrated, the waveform is not
  double gain_calibration = DS::RunStore::GetCurrentRun()->GetChannelStatus()->GetChargeScaleByPMTID(pmtid);

  std::vector<SeedPE> pes = ReadSeed(digitpmt, gain_calibration);
  if (pes.empty()) {
    return;
  }

  std::vector<double> voltWfm = WaveformUtil::ADCtoVoltage(digitWfm, fVoltageRes, pedestal);
  TemplateShape shape = ConfiguredShape();
  double width_mean_square = shape.second * shape.second;
  if (width_from_pmtpulse) shape = ShapeForPMT(pmtid, width_mean_square);

  for (const Cluster& cluster : BuildClusters(pes, static_cast<int>(voltWfm.size()))) {
    FitCluster(cluster, voltWfm, shape, width_mean_square, fit_result, gain_calibration);
  }
}

}  // namespace RAT
