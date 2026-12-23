#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cmath>
#include <cstdio>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "whisper.h"

namespace py = pybind11;

static void whisper_quiet_log(enum ggml_log_level level, const char* text, void* user_data) {
  (void)user_data;
  if (level == GGML_LOG_LEVEL_DEBUG || level == GGML_LOG_LEVEL_INFO ||
      level == GGML_LOG_LEVEL_CONT) {
    return;
  }
  fputs(text, stderr);
  fflush(stderr);
}

class WhisperContext {
 public:
  WhisperContext(const std::string& model_path, bool use_gpu, bool flash_attn) {
    auto cparams = whisper_context_default_params();
    cparams.use_gpu = use_gpu;
    cparams.flash_attn = flash_attn;
    ctx_ = whisper_init_from_file_with_params(model_path.c_str(), cparams);
    if (!ctx_) {
      throw std::runtime_error("Failed to load whisper model: " + model_path);
    }
  }

  ~WhisperContext() { close(); }

  WhisperContext(const WhisperContext&) = delete;
  WhisperContext& operator=(const WhisperContext&) = delete;

  void close() {
    if (ctx_) {
      whisper_free(ctx_);
      ctx_ = nullptr;
    }
  }

  py::tuple transcribe(
      py::array_t<float, py::array::c_style | py::array::forcecast> pcm,
      const std::string& language,
      const std::string& initial_prompt,
      int n_threads,
      float no_speech_thold,
      float logprob_thold,
      const std::vector<std::string>& lang_probs_for) {
    if (!ctx_) {
      throw std::runtime_error("whisper context is closed");
    }
    py::buffer_info buf = pcm.request();
    if (buf.ndim != 1) {
      throw std::runtime_error("PCM must be 1-D float32 array");
    }
    const float* samples = static_cast<const float*>(buf.ptr);
    const int n_samples = static_cast<int>(buf.size);
    if (n_samples <= 0) {
      return py::make_tuple(std::string(), 1.0f, py::dict(), 0.0f);
    }

    auto wparams = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wparams.n_threads = n_threads > 0 ? n_threads : 4;
    wparams.language = (language.empty() || language == "auto") ? nullptr : language.c_str();
    wparams.detect_language = false;
    wparams.translate = false;
    wparams.initial_prompt = initial_prompt.empty() ? nullptr : initial_prompt.c_str();
    wparams.no_context = true;
    wparams.no_timestamps = true;
    wparams.single_segment = true;
    wparams.print_special = false;
    wparams.print_progress = false;
    wparams.print_realtime = false;
    wparams.print_timestamps = false;
    wparams.suppress_blank = true;
    wparams.suppress_nst = true;
    wparams.no_speech_thold = no_speech_thold;
    wparams.logprob_thold = logprob_thold;
    wparams.temperature = 0.0f;
    wparams.temperature_inc = 0.0f;

    int rc = 0;
    std::string out;
    float max_nsp = 0.0f;
    std::vector<std::pair<std::string, float>> lang_probs;
    double logprob_sum = 0.0;
    int logprob_n = 0;
    {
      py::gil_scoped_release release;
      rc = whisper_full(ctx_, wparams, samples, n_samples);
      if (rc == 0) {
        const whisper_token eot = whisper_token_eot(ctx_);
        const int n_seg = whisper_full_n_segments(ctx_);
        for (int i = 0; i < n_seg; ++i) {
          const char* seg = whisper_full_get_segment_text(ctx_, i);
          if (seg) {
            out += seg;
          }
          const float nsp = whisper_full_get_segment_no_speech_prob(ctx_, i);
          if (nsp > max_nsp) {
            max_nsp = nsp;
          }
          const int n_tok = whisper_full_n_tokens(ctx_, i);
          for (int j = 0; j < n_tok; ++j) {
            const whisper_token_data td = whisper_full_get_token_data(ctx_, i, j);
            if (td.id < eot) {
              logprob_sum += td.plog;
              ++logprob_n;
            }
          }
        }
        // Language probabilities from the encoder output whisper_full just produced:
        // one decoder step on <|startoftranscript|>, no second encoder pass.
        if (!lang_probs_for.empty()) {
          whisper_token sot = whisper_token_sot(ctx_);
          if (whisper_decode(ctx_, &sot, 1, 0, wparams.n_threads) == 0) {
            const float* logits = whisper_get_logits(ctx_);
            const int max_id = whisper_lang_max_id();
            double peak = -1e30;
            for (int id = 0; id <= max_id; ++id) {
              peak = std::max(peak, static_cast<double>(logits[whisper_token_lang(ctx_, id)]));
            }
            double sum = 0.0;
            for (int id = 0; id <= max_id; ++id) {
              sum += std::exp(logits[whisper_token_lang(ctx_, id)] - peak);
            }
            for (const auto& code : lang_probs_for) {
              const int id = whisper_lang_id(code.c_str());
              if (id >= 0 && sum > 0.0) {
                lang_probs.emplace_back(
                    code, static_cast<float>(std::exp(logits[whisper_token_lang(ctx_, id)] - peak) / sum));
              }
            }
          }
        }
      }
    }
    if (rc != 0) {
      throw std::runtime_error("whisper_full failed with code " + std::to_string(rc));
    }
    py::dict probs;
    for (const auto& item : lang_probs) {
      probs[py::str(item.first)] = item.second;
    }
    // Mean token log-probability: transcripts below about -0.9 are usually wrong.
    const float avg_logprob = logprob_n > 0 ? static_cast<float>(logprob_sum / logprob_n) : 0.0f;
    return py::make_tuple(out, max_nsp, probs, avg_logprob);
  }

 private:
  whisper_context* ctx_ = nullptr;
};

PYBIND11_MODULE(puppet_whisper, m) {
  m.doc() = "pybind11 bindings for whisper.cpp GPU/CPU STT";

  whisper_log_set(whisper_quiet_log, nullptr);

  py::class_<WhisperContext>(m, "Context")
      .def(py::init<const std::string&, bool, bool>(),
           py::arg("model_path"),
           py::arg("use_gpu") = true,
           py::arg("flash_attn") = true)
      .def("transcribe",
           &WhisperContext::transcribe,
           py::arg("pcm"),
           py::arg("language") = "en",
           py::arg("initial_prompt") = "",
           py::arg("n_threads") = 4,
           py::arg("no_speech_thold") = 0.6f,
           py::arg("logprob_thold") = -1.0f,
           py::arg("lang_probs_for") = std::vector<std::string>())
      .def("close", &WhisperContext::close);

  m.def(
      "load",
      [](const std::string& path, bool use_gpu, bool flash_attn) {
        return new WhisperContext(path, use_gpu, flash_attn);
      },
      py::arg("model_path"),
      py::arg("use_gpu") = true,
      py::arg("flash_attn") = true,
      py::return_value_policy::take_ownership);
}
