// ============================================================================
//  Makers - Face Parsing
//  DeepLabv3+ r50 Semantic Segmentation - wxWidgets (ONNX)
//
//  Single-file application: inference engine + wxWidgets GUI.
//  Modes   : Image / Video / Webcam / Folder (4 random images -> 2x2 grid)
//  Extras  : CUDA with CPU fallback, 3 colour palettes (floating buttons),
//            preprocessing options (mean/std, /255 normalize, BGR/RGB)
//  Requires: wxWidgets 3.2+, OpenCV 4.x, ONNX Runtime (C++ API), C++17
// ============================================================================
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#ifdef _MSC_VER
#ifdef _DEBUG
#pragma comment(linker, "/SUBSYSTEM:CONSOLE")
#else
#pragma comment(linker, "/SUBSYSTEM:WINDOWS")
#pragma comment(linker, "/ENTRY:mainCRTStartup")
#endif
#pragma comment(linker, "/manifestdependency:\"type='win32' name='Microsoft.Windows.Common-Controls' version='6.0.0.0' processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")
#endif
#include <cstdio>

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>
#include <opencv2/core/utils/logger.hpp>

#include <wx/wx.h>
#include <wx/artprov.h>
#include <wx/bmpbndl.h>
#include <wx/busyinfo.h>
#include <wx/datetime.h>
#include <wx/dcbuffer.h>
#include <wx/dir.h>
#include <wx/file.h>
#include <wx/filename.h>
#include <wx/listctrl.h>
#include <wx/notebook.h>
#include <wx/stdpaths.h>
#include <wx/stopwatch.h>
#include <wx/timer.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

// ============================================================================
//  Common helpers
// ============================================================================
static wxString MakersTitle() {
    return wxString::FromUTF8("\xF0\x9F\x93\x9F Makers - Face Parsing");  // U+1F4DF pager
}
static const char* kAppTitle = "DeepLabv3+ r50 Semantic Segmentation - wxWidgets (ONNX)";
static const char* kDefaultModel = "deeplabv3_plus_v2_LaPa.onnx";

using DetSummary = std::vector<std::pair<int, float>>;  // (classId, area %)

// preprocessing options (see UI "Preprocessing")
struct PreCfg {
    int meanStd = 0;      // 0 = None, 1 = ImageNet, 2 = all 0.5 / 0.5
    bool normalize = false;  // divide by 255
    int order = 1;        // 0 = BGR, 1 = RGB
};

struct Settings {
    std::atomic<float> alpha{ 0.50f };
    std::atomic<int> palette{ 0 };
    std::atomic<int> meanStd{ 0 };
    std::atomic<bool> normalize{ false };
    std::atomic<int> order{ 1 };
    PreCfg Pre() const { return PreCfg{ meanStd.load(), normalize.load(), order.load() }; }
};

static cv::Mat ReadImageFile(const wxString& path) {
    wxFile f(path, wxFile::read);
    if (!f.IsOpened()) return cv::Mat();
    wxFileOffset len = f.Length();
    if (len <= 0) return cv::Mat();
    std::vector<uchar> buf((size_t)len);
    if (f.Read(buf.data(), (size_t)len) != len) return cv::Mat();
    return cv::imdecode(buf, cv::IMREAD_COLOR);
}

static bool SaveImageFile(const wxString& path, const cv::Mat& img) {
    wxString ext = wxFileName(path).GetExt().Lower();
    wxString dotExt = "." + (ext.empty() ? wxString("png") : ext);
    std::vector<uchar> buf;
    std::vector<int> params;
    if (ext == "jpg" || ext == "jpeg") params = { cv::IMWRITE_JPEG_QUALITY, 95 };
    if (!cv::imencode(std::string(dotExt.utf8_str()), img, buf, params)) return false;
    wxFile out(path, wxFile::write);
    if (!out.IsOpened()) return false;
    return out.Write(buf.data(), buf.size()) == buf.size();
}

static wxColour ToWx(const cv::Scalar& bgr) {
    return wxColour((unsigned char)bgr[2], (unsigned char)bgr[1], (unsigned char)bgr[0]);
}
static double Luma(const cv::Scalar& bgr) {
    return 0.299 * bgr[2] + 0.587 * bgr[1] + 0.114 * bgr[0];
}

// ============================================================================
//  Inference engine (ONNX Runtime) - semantic face parsing
// ============================================================================
class FaceParser {
public:
    static const int kPalettes = 3;
    static const char* PaletteName(int i) {
        static const char* n[kPalettes] = { "Classic", "Swap RGB", "Fun Mix" };
        return n[std::clamp(i, 0, kPalettes - 1)];
    }

    FaceParser() : env_(ORT_LOGGING_LEVEL_ERROR, "FaceParsingWx") { BuildClasses(11); }

    bool Loaded() const { return session_ != nullptr; }
    int NumClasses() const { return (int)names_.size(); }
    int InputW() const { return inW_; }
    int InputH() const { return inH_; }
    const wxString& ModelName() const { return modelName_; }
    const std::string& Provider() const { return provider_; }
    const std::string& GpuNote() const { return gpuNote_; }
    const std::string& LastError() const { return lastErr_; }
    bool InputIsNCHW() const { return nchwIn_; }

    std::string NameOf(int c) const {
        if (c >= 0 && c < (int)names_.size()) return names_[c];
        return "class " + std::to_string(c);
    }
    cv::Scalar ColorOf(int c, int pal) const {
        pal = std::clamp(pal, 0, kPalettes - 1);
        const auto& p = palettes_[pal];
        if (p.empty()) return cv::Scalar(0, 255, 0);
        cv::Vec3b v = p[(size_t)std::max(0, c) % p.size()];
        return cv::Scalar(v[0], v[1], v[2]);
    }

    bool Load(const wxString& path, std::string& err, bool useGpu) {
        bool ok = LoadNoWarm(path, err, useGpu);
        if (ok) Warmup();
        return ok;
    }

    void Warmup() {
        cv::Mat g(480, 640, CV_8UC3, cv::Scalar(114, 114, 114));
        Infer(g, PreCfg());
    }

    bool LoadNoWarm(const wxString& path, std::string& err, bool useGpu) {
        std::lock_guard<std::mutex> lk(mtx_);
        try {
#ifdef _WIN32
            std::wstring p = path.ToStdWstring();
#else
            std::string p = path.utf8_string();
#endif
            auto makeSession = [&](bool gpu) {
                Ort::SessionOptions so;
                unsigned hw = std::thread::hardware_concurrency();
                so.SetIntraOpNumThreads((int)std::clamp(hw / 2, 1u, 8u));
                so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
                if (gpu) {
                    OrtCUDAProviderOptions cuda;
                    cuda.device_id = 0;
                    so.AppendExecutionProvider_CUDA(cuda);
                }
                return std::make_unique<Ort::Session>(env_, p.c_str(), so);
                };

            std::unique_ptr<Ort::Session> session;
            std::string provider = "CPU", note;
            if (useGpu) {
                auto avail = Ort::GetAvailableProviders();
                bool hasCuda = std::find(avail.begin(), avail.end(), std::string("CUDAExecutionProvider")) != avail.end();
                if (!hasCuda) {
                    note = "this onnxruntime build has no CUDA provider (use the GPU build of ONNX Runtime)";
                }
                else {
                    try {
                        session = makeSession(true);
                        provider = "CUDA";
                    }
                    catch (const std::exception& e) {
                        note = std::string("CUDA init failed: ") + e.what() +
                            " | check CUDA Toolkit + cuDNN versions and PATH";
                    }
                }
            }
            if (!session) session = makeSession(false);  // fall back to CPU
            Ort::AllocatorWithDefaultOptions alloc;

            if (session->GetInputCount() < 1 || session->GetOutputCount() < 1)
                throw std::runtime_error("Model needs at least 1 input and 1 output.");

            std::string inName, outName;
            {
                auto n = session->GetInputNameAllocated(0, alloc);
                inName = n.get();
                auto o = session->GetOutputNameAllocated(0, alloc);
                outName = o.get();
            }

            int inW = 512, inH = 512;
            bool nchw = false;
            {
                Ort::TypeInfo ti = session->GetInputTypeInfo(0);
                auto info = ti.GetTensorTypeAndShapeInfo();
                if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                    throw std::runtime_error("Only FP32 input models are supported.");
                auto shp = info.GetShape();
                if (shp.size() != 4) throw std::runtime_error("Input must be a 4D tensor.");
                if (shp[1] == 3) {  // NCHW
                    nchw = true;
                    if (shp[2] > 0) inH = (int)shp[2];
                    if (shp[3] > 0) inW = (int)shp[3];
                }
                else {              // NHWC
                    if (shp[1] > 0) inH = (int)shp[1];
                    if (shp[2] > 0) inW = (int)shp[2];
                }
            }

            int nc = 11;
            {
                Ort::TypeInfo ti = session->GetOutputTypeInfo(0);
                auto shp = ti.GetTensorTypeAndShapeInfo().GetShape();
                if (shp.size() == 4) {
                    int g = -1;
                    if (shp[3] > 0 && (shp[1] <= 0 || shp[3] < shp[1])) g = (int)shp[3];
                    else if (shp[1] > 0) g = (int)shp[1];
                    if (g > 1) nc = g;
                }
            }

            session_ = std::move(session);
            provider_ = provider;
            gpuNote_ = note;
            inName_ = inName;
            outName_ = outName;
            inW_ = inW;
            inH_ = inH;
            nchwIn_ = nchw;
            BuildClasses(nc);
            modelName_ = wxFileName(path).GetFullName();
            return true;
        }
        catch (const std::exception& e) {
            err = e.what();
            return false;
        }
    }

    // Returns a CV_8UC1 label map (model output resolution). Empty on failure.
    cv::Mat Infer(const cv::Mat& img, const PreCfg& pc) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!session_ || img.empty()) return cv::Mat();
        try {
            cv::Mat src = img;
            if (src.channels() == 4) cv::cvtColor(src, src, cv::COLOR_BGRA2BGR);
            else if (src.channels() == 1) cv::cvtColor(src, src, cv::COLOR_GRAY2BGR);

            cv::Mat resized;
            cv::resize(src, resized, cv::Size(inW_, inH_), 0, 0, cv::INTER_LINEAR);

            // ---- preprocessing options ----
            static const float IM_MEAN[3] = { 0.485f, 0.456f, 0.406f };
            static const float IM_STD[3] = { 0.229f, 0.224f, 0.225f };
            float mean[3] = { 0, 0, 0 }, inv[3] = { 1, 1, 1 };  // mean/std stored in RGB order
            if (pc.meanStd == 1) {
                for (int i = 0; i < 3; ++i) { mean[i] = IM_MEAN[i]; inv[i] = 1.f / IM_STD[i]; }
            }
            else if (pc.meanStd == 2) {
                for (int i = 0; i < 3; ++i) { mean[i] = 0.5f; inv[i] = 2.f; }
            }
            const float scale = pc.normalize ? (1.f / 255.f) : 1.f;
            int srcIdx[3];
            float m[3], iv[3];
            for (int c = 0; c < 3; ++c) {
                int rgbIdx = (pc.order == 1) ? c : 2 - c;  // which colour this output channel holds
                srcIdx[c] = 2 - rgbIdx;                    // OpenCV Mat is BGR
                m[c] = mean[rgbIdx];
                iv[c] = inv[rgbIdx];
            }

            const size_t plane = (size_t)inW_ * inH_;
            input_.resize(plane * 3);
            float* dst = input_.data();
            const bool nchw = nchwIn_;
            const int W = inW_, H = inH_;
            for (int y = 0; y < H; ++y) {
                const uchar* row = resized.ptr<uchar>(y);
                for (int x = 0; x < W; ++x) {
                    const uchar* px = row + x * 3;
                    for (int c = 0; c < 3; ++c) {
                        float v = ((float)px[srcIdx[c]] * scale - m[c]) * iv[c];
                        if (nchw) dst[c * plane + (size_t)y * W + x] = v;
                        else dst[((size_t)y * W + x) * 3 + c] = v;
                    }
                }
            }

            // ---- run ----
            Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            std::vector<int64_t> dims = nchw ? std::vector<int64_t>{ 1, 3, inH_, inW_ }
            : std::vector<int64_t>{ 1, inH_, inW_, 3 };
            Ort::Value in = Ort::Value::CreateTensor<float>(mi, input_.data(), input_.size(), dims.data(), dims.size());
            const char* inNames[] = { inName_.c_str() };
            const char* outNames[] = { outName_.c_str() };
            auto outs = session_->Run(Ort::RunOptions{ nullptr }, inNames, &in, 1, outNames, 1);

            auto& ot = outs.front();
            auto info = ot.GetTensorTypeAndShapeInfo();
            auto shp = info.GetShape();
            auto et = info.GetElementType();
            int h = 0, w = 0, C = 1;
            bool nhwc = true;
            if (shp.size() == 4) {
                if (shp[3] < shp[1]) { nhwc = true; h = (int)shp[1]; w = (int)shp[2]; C = (int)shp[3]; }
                else { nhwc = false; C = (int)shp[1]; h = (int)shp[2]; w = (int)shp[3]; }
            }
            else if (shp.size() == 3) {  // [1,h,w] label map
                h = (int)shp[1]; w = (int)shp[2]; C = 1;
            }
            else return cv::Mat();
            if (h <= 0 || w <= 0) return cv::Mat();

            cv::Mat mask(h, w, CV_8UC1);
            if (C == 1) {
                const size_t n = (size_t)h * w;
                auto fill = [&](auto* p) {
                    for (size_t i = 0; i < n; ++i)
                        mask.data[i] = (uchar)std::clamp<long long>((long long)p[i], 0, 255);
                    };
                if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) fill(ot.GetTensorData<int64_t>());
                else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32) fill(ot.GetTensorData<int32_t>());
                else if (et == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) fill(ot.GetTensorData<float>());
                else throw std::runtime_error("Unsupported output element type.");
                double mn, mx;
                cv::minMaxLoc(mask, &mn, &mx);
                if ((int)mx + 1 > (int)names_.size()) BuildClasses((int)mx + 1);
            }
            else {
                if (et != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                    throw std::runtime_error("Only FP32 logits output is supported.");
                const float* d = ot.GetTensorData<float>();
                const size_t HW = (size_t)h * w;
                const size_t ps = nhwc ? (size_t)C : 1, cs = nhwc ? 1 : HW;
                cv::parallel_for_(cv::Range(0, h), [&](const cv::Range& r) {
                    for (int y = r.start; y < r.end; ++y) {
                        uchar* mrow = mask.ptr<uchar>(y);
                        for (int x = 0; x < w; ++x) {
                            const size_t base = ((size_t)y * w + x) * ps;
                            float best = d[base];
                            int bi = 0;
                            for (int c = 1; c < C; ++c) {
                                float v = d[base + (size_t)c * cs];
                                if (v > best) { best = v; bi = c; }
                            }
                            mrow[x] = (uchar)bi;
                        }
                    }
                    });
                if (C != (int)names_.size()) BuildClasses(C);
            }
            return mask;
        }
        catch (const std::exception& e) {
            lastErr_ = e.what();
            return cv::Mat();
        }
    }

    // Colourise the label map and blend over a copy of src
    cv::Mat Render(const cv::Mat& src, const cv::Mat& labels, float alpha, int pal) const {
        if (labels.empty() || src.empty()) return src.clone();
        pal = std::clamp(pal, 0, kPalettes - 1);
        cv::Mat lab;
        if (labels.size() != src.size()) cv::resize(labels, lab, src.size(), 0, 0, cv::INTER_NEAREST);
        else lab = labels;
        cv::Mat lab3, color;
        cv::cvtColor(lab, lab3, cv::COLOR_GRAY2BGR);
        cv::LUT(lab3, luts_[pal], color);
        cv::Mat out;
        cv::addWeighted(src, 1.0 - alpha, color, alpha, 0, out);
        return out;
    }

private:
    static cv::Vec3b Rgb(int r, int g, int b) { return cv::Vec3b((uchar)b, (uchar)g, (uchar)r); }

    static cv::Vec3b Generated(int i, int sat, int val) {
        float h = std::fmod(i * 0.61803398875f, 1.0f) * 179.f;
        cv::Mat hsv(1, 1, CV_8UC3, cv::Scalar(h, sat, val)), bgr;
        cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
        return bgr.at<cv::Vec3b>(0, 0);
    }

    void BuildClasses(int nc) {
        static const char* lapa[11] = { "background", "skin", "left eyebrow", "right eyebrow", "left eye",
                                        "right eye", "nose", "upper lip", "inner mouth", "lower lip", "hair" };
        names_.clear();
        for (int i = 0; i < nc; ++i)
            names_.push_back(nc == 11 ? lapa[i] : "class " + std::to_string(i));

        // Classic = the original palette (stored as BGR, exactly like the CLI version)
        static const cv::Vec3b classic[11] = {
            {0, 0, 0}, {0, 153, 255}, {102, 255, 153}, {0, 204, 153}, {255, 255, 102}, {255, 255, 204},
            {255, 153, 0}, {255, 102, 255}, {102, 0, 51}, {255, 204, 255}, {102, 0, 255} };
        // Fun Mix = candy colours (given as RGB)
        static const cv::Vec3b fun[11] = {
            Rgb(45, 27, 78),   Rgb(255, 183, 197), Rgb(255, 214, 102), Rgb(255, 160, 64),  Rgb(102, 224, 255),
            Rgb(140, 255, 200), Rgb(255, 120, 200), Rgb(255, 70, 110),  Rgb(130, 40, 110),  Rgb(255, 140, 160),
            Rgb(160, 120, 255) };

        for (int p = 0; p < kPalettes; ++p) palettes_[p].assign(nc, cv::Vec3b());
        for (int i = 0; i < nc; ++i) {
            cv::Vec3b c = (i < 11) ? classic[i] : Generated(i, 230, 255);
            palettes_[0][i] = c;
            palettes_[1][i] = cv::Vec3b(c[2], c[1], c[0]);  // swap R <-> B
            palettes_[2][i] = (i < 11) ? fun[i] : Generated(i, 150, 255);
        }
        for (int p = 0; p < kPalettes; ++p) {
            luts_[p] = cv::Mat(1, 256, CV_8UC3);
            for (int i = 0; i < 256; ++i)
                luts_[p].at<cv::Vec3b>(0, i) = palettes_[p][(size_t)i % palettes_[p].size()];
        }
    }

    Ort::Env env_;
    std::unique_ptr<Ort::Session> session_;
    std::mutex mtx_;
    std::string inName_, outName_;
    int inW_ = 512, inH_ = 512;
    bool nchwIn_ = false;
    std::vector<float> input_;
    std::vector<std::string> names_;
    std::vector<cv::Vec3b> palettes_[kPalettes];
    cv::Mat luts_[kPalettes];
    wxString modelName_;
    std::string provider_ = "CPU", gpuNote_, lastErr_;
};

static DetSummary Summarize(const cv::Mat& labels) {
    DetSummary s;
    if (labels.empty()) return s;
    int cnt[256] = { 0 };
    for (int y = 0; y < labels.rows; ++y) {
        const uchar* r = labels.ptr<uchar>(y);
        for (int x = 0; x < labels.cols; ++x) ++cnt[r[x]];
    }
    const float total = (float)labels.total();
    for (int c = 0; c < 256; ++c)
        if (cnt[c] > 0) s.emplace_back(c, 100.f * cnt[c] / total);
    std::sort(s.begin(), s.end(), [](auto& a, auto& b) { return a.second > b.second; });
    return s;
}

// ============================================================================
//  Background stream worker (video file / webcam)
// ============================================================================
struct Packet {
    cv::Mat img;
    double fps = 0, ms = 0;
    DetSummary dets;
};

class StreamWorker {
public:
    struct Source { bool isCam = false; int camIndex = 0; std::string path; };
    struct Callbacks {
        std::function<void(bool, wxString)> onOpen;
        std::function<void(std::shared_ptr<Packet>)> onPacket;
        std::function<void(wxString)> onEnd;
    };

    StreamWorker(FaceParser& e, Settings& s, Source src, Callbacks cb, std::shared_ptr<std::atomic<int>> pending)
        : eng_(e), set_(s), src_(std::move(src)), cb_(std::move(cb)), pending_(std::move(pending)) {
        th_ = std::thread(&StreamWorker::Run, this);
    }
    ~StreamWorker() {
        stop_ = true;
        if (th_.joinable()) th_.join();
    }
    void SetPaused(bool p) { paused_ = p; }

private:
    static double Now() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static void SleepSec(double s) {
        if (s > 0) std::this_thread::sleep_for(std::chrono::duration<double>(s));
    }

    void Run() {
        cv::VideoCapture cap;
        bool ok = false;
        if (src_.isCam) {
#ifdef _WIN32
            ok = cap.open(src_.camIndex, cv::CAP_DSHOW);
#else
            ok = cap.open(src_.camIndex);
#endif
            if (ok) {
                cap.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
                cap.set(cv::CAP_PROP_FRAME_HEIGHT, 720);
            }
        }
        else {
            ok = cap.open(src_.path);
        }
        if (!ok || !cap.isOpened()) {
            cb_.onOpen(false, "Could not open the source.");
            return;
        }
        double srcFps = cap.get(cv::CAP_PROP_FPS);
        if (!(srcFps > 1.0 && srcFps < 241.0)) srcFps = 30.0;
        int w = (int)cap.get(cv::CAP_PROP_FRAME_WIDTH), h = (int)cap.get(cv::CAP_PROP_FRAME_HEIGHT);
        long frames = (long)cap.get(cv::CAP_PROP_FRAME_COUNT);
        wxString info = wxString::Format("%d x %d @ %.0f fps", w, h, srcFps);
        if (!src_.isCam && frames > 0) info += wxString::Format("  |  %ld frames", frames);
        cb_.onOpen(true, info);

        int failures = 0;
        double last = Now(), ema = 0;
        while (!stop_) {
            if (paused_) {
                SleepSec(0.03);
                last = Now();
                continue;
            }
            double t0 = Now();
            cv::Mat frame;
            if (!cap.read(frame) || frame.empty()) {
                if (!src_.isCam) {
                    cb_.onEnd("Video finished");
                    return;
                }
                if (++failures > 40) {
                    cb_.onEnd("Camera stopped delivering frames");
                    return;
                }
                SleepSec(0.02);
                continue;
            }
            failures = 0;
            while (pending_->load() > 1 && !stop_) SleepSec(0.001);
            if (stop_) break;

            cv::Mat labels = eng_.Infer(frame, set_.Pre());
            double tInf = Now();
            cv::Mat out = eng_.Render(frame, labels, set_.alpha, set_.palette);

            if (!src_.isCam) SleepSec(1.0 / srcFps - (Now() - t0));  // keep real-time pace

            double now = Now();
            double inst = 1.0 / std::max(1e-6, now - last);
            last = now;
            ema = (ema <= 0) ? inst : (0.85 * ema + 0.15 * inst);

            auto pkt = std::make_shared<Packet>();
            pkt->img = out;
            pkt->fps = ema;
            pkt->ms = (tInf - t0) * 1000.0;
            pkt->dets = Summarize(labels);
            pending_->fetch_add(1);
            cb_.onPacket(pkt);
        }
    }

    FaceParser& eng_;
    Settings& set_;
    Source src_;
    Callbacks cb_;
    std::shared_ptr<std::atomic<int>> pending_;
    std::atomic<bool> stop_{ false }, paused_{ false };
    std::thread th_;
};

// ============================================================================
//  IDs
// ============================================================================
enum {
    ID_LOAD_MODEL = wxID_HIGHEST + 1,
    ID_IMG_OPEN, ID_IMG_CLEAR, ID_IMG_SAVE,
    ID_VID_OPEN, ID_VID_PLAY, ID_VID_STOP, ID_VID_CLEAR,
    ID_CAM_START, ID_CAM_SWAP, ID_CAM_STOP, ID_CAM_CLEAR, ID_CAM_CAPTURE, ID_CAM_RESCAN,
    ID_DIR_OPEN, ID_DIR_SHUFFLE, ID_DIR_CLEAR, ID_DIR_SAVE,
    ID_SL_ALPHA, ID_SL_RESET,
    ID_CH_MEAN, ID_CHK_NORM, ID_CH_ORDER,
    ID_PAL0, ID_PAL1, ID_PAL2,   // keep contiguous
    ID_DEBOUNCE,
    ID_CHK_GPU
};

// ============================================================================
//  ViewCanvas: sharp aspect-correct display + floating colour-palette buttons
// ============================================================================
class ViewCanvas : public wxPanel {
public:
    ViewCanvas(wxWindow* parent, const wxString& placeholder, bool live = false)
        : wxPanel(parent, wxID_ANY, wxDefaultPosition, wxDefaultSize, wxFULL_REPAINT_ON_RESIZE),
        placeholder_(placeholder), live_(live) {
        SetBackgroundStyle(wxBG_STYLE_PAINT);
        SetMinSize(wxSize(FromDIP(320), FromDIP(240)));
        Bind(wxEVT_PAINT, &ViewCanvas::OnPaint, this);
        Bind(wxEVT_MOTION, &ViewCanvas::OnMove, this);
        Bind(wxEVT_LEAVE_WINDOW, [this](wxMouseEvent&) { SetHover(-1); });
        Bind(wxEVT_LEFT_UP, &ViewCanvas::OnUp, this);
    }

    void SetImages(std::vector<cv::Mat> imgs, int cols = 1, int rows = 0) {
        images_ = std::move(imgs);
        cols_ = std::max(1, cols);
        rows_ = rows;
        dirty_ = true;
        Refresh(false);
    }
    void SetCaptions(std::vector<wxString> c) { captions_ = std::move(c); Refresh(false); }
    void SetOverlay(const wxString& s) { overlay_ = s; }
    void SetPalette(int p) { pal_ = p; Refresh(false); }
    void Clear() {
        images_.clear();
        captions_.clear();
        overlay_.clear();
        dirty_ = true;
        SetHover(-1);
        Refresh(false);
    }
    bool HasImages() const { return !images_.empty(); }

private:
    double PixelScale() const {
#ifdef __WXMSW__
        return 1.0;
#else
        return GetContentScaleFactor();
#endif
    }

    // ---- floating palette buttons
    wxRect PillRect(int i) const {
        wxSize sz = GetClientSize();
        int w = FromDIP(138), h = FromDIP(36), gap = FromDIP(10);
        int total = FaceParser::kPalettes * w + (FaceParser::kPalettes - 1) * gap;
        return wxRect((sz.x - total) / 2 + i * (w + gap), sz.y - h - FromDIP(18), w, h);
    }
    int HitPill(const wxPoint& p) const {
        if (images_.empty()) return -1;
        for (int i = 0; i < FaceParser::kPalettes; ++i)
            if (PillRect(i).Contains(p)) return i;
        return -1;
    }
    void SetHover(int h) {
        if (h == hover_) return;
        hover_ = h;
        SetCursor(wxCursor(h >= 0 ? wxCURSOR_HAND : wxCURSOR_ARROW));
        Refresh(false);
    }
    void OnMove(wxMouseEvent& e) { SetHover(HitPill(e.GetPosition())); }
    void OnUp(wxMouseEvent& e) {
        int i = HitPill(e.GetPosition());
        if (i < 0) return;
        wxCommandEvent ev(wxEVT_BUTTON, ID_PAL0 + i);
        ev.SetEventObject(this);
        ProcessWindowEvent(ev);  // command events bubble up to the frame
    }
    void DrawPalettePills(wxDC& dc) {
        static const wxColour active[3] = { wxColour(255, 112, 67), wxColour(124, 77, 255), wxColour(255, 64, 160) };
        static const wxColour sw[3][3] = {
            { wxColour(255, 153, 0), wxColour(153, 255, 102), wxColour(153, 204, 0) },
            { wxColour(0, 153, 255), wxColour(153, 255, 102), wxColour(0, 204, 153) },
            { wxColour(255, 183, 197), wxColour(255, 214, 102), wxColour(102, 224, 255) } };
        wxFont bf = GetFont();
        bf.MakeBold();
        dc.SetFont(bf);
        for (int i = 0; i < FaceParser::kPalettes; ++i) {
            wxRect r = PillRect(i);
            bool on = (i == pal_), hv = (i == hover_);
            dc.SetPen(wxPen(on ? *wxWHITE : wxColour(140, 120, 210), on ? 2 : 1));
            dc.SetBrush(wxBrush(on ? active[i] : hv ? wxColour(70, 56, 120) : wxColour(30, 22, 58)));
            dc.DrawRoundedRectangle(r, r.height / 2.0);
            int rad = FromDIP(4), cx = r.x + FromDIP(16);
            dc.SetPen(*wxTRANSPARENT_PEN);
            for (int k = 0; k < 3; ++k) {
                dc.SetBrush(wxBrush(sw[i][k]));
                dc.DrawCircle(cx + k * FromDIP(9), r.y + r.height / 2, rad);
            }
            wxString t = FaceParser::PaletteName(i);
            wxSize te = dc.GetTextExtent(t);
            dc.SetTextForeground(on ? *wxWHITE : wxColour(232, 224, 255));
            dc.DrawText(t, r.x + FromDIP(48), r.y + (r.height - te.y) / 2);
        }
    }

    void Rebuild(const wxSize& sz) {
        const int n = (int)images_.size();
        const int cols = cols_;
        const int rows = rows_ > 0 ? rows_ : (n + cols - 1) / cols;
        const int gap = (cols * rows > 1) ? FromDIP(10) : FromDIP(4);
        const int cw = (sz.x - gap * (cols + 1)) / cols;
        const int ch = (sz.y - gap * (rows + 1)) / rows;
        cells_.assign(n, wxRect());
        bmps_.assign(n, wxBitmap());
        pos_.assign(n, wxPoint());
        cacheSize_ = sz;
        dirty_ = false;
        if (cw < 8 || ch < 8) return;
        const double ps = PixelScale();
        for (int i = 0; i < n; ++i) {
            int c = i % cols, r = i / cols;
            wxRect cell(gap + c * (cw + gap), gap + r * (ch + gap), cw, ch);
            cells_[i] = cell;
            const cv::Mat& m = images_[i];
            if (m.empty()) continue;
            double s = std::min((double)cw / m.cols, (double)ch / m.rows);
            int tw = std::max(1, (int)std::lround(m.cols * s));
            int th = std::max(1, (int)std::lround(m.rows * s));
            int pw = std::max(1, (int)std::lround(tw * ps));
            int ph = std::max(1, (int)std::lround(th * ps));
            int interp = (pw < m.cols) ? cv::INTER_AREA : (live_ ? cv::INTER_LINEAR : cv::INTER_CUBIC);
            cv::Mat scaled, rgb;
            cv::resize(m, scaled, cv::Size(pw, ph), 0, 0, interp);
            cv::cvtColor(scaled, rgb, cv::COLOR_BGR2RGB);
            if (!rgb.isContinuous()) rgb = rgb.clone();
            wxImage wi(pw, ph);
            std::memcpy(wi.GetData(), rgb.data, (size_t)pw * ph * 3);
            wxBitmap bmp(wi);
#ifndef __WXMSW__
            bmp.SetScaleFactor(ps);
#endif
            bmps_[i] = bmp;
            pos_[i] = wxPoint(cell.x + (cw - tw) / 2, cell.y + (ch - th) / 2);
        }
    }

    void DrawPill(wxDC& dc, const wxString& text, wxPoint pt, const wxColour& bg, const wxColour& fg,
        const wxColour& border, int maxW = 0) {
        wxString t = text;
        if (maxW > 0) t = wxControl::Ellipsize(t, dc, wxELLIPSIZE_MIDDLE, maxW);
        wxSize ext = dc.GetTextExtent(t);
        wxRect r(pt.x, pt.y, ext.x + FromDIP(20), ext.y + FromDIP(10));
        dc.SetPen(wxPen(border, 1));
        dc.SetBrush(wxBrush(bg));
        dc.DrawRoundedRectangle(r, r.height / 2.0);
        dc.SetTextForeground(fg);
        dc.DrawText(t, r.x + FromDIP(10), r.y + FromDIP(5));
    }

    void OnPaint(wxPaintEvent&) {
        wxAutoBufferedPaintDC dc(this);
        const wxSize sz = GetClientSize();
        dc.GradientFillLinear(wxRect(sz), wxColour(36, 24, 70), wxColour(58, 32, 98), wxSOUTH);

        if (images_.empty()) {
            wxRect r(FromDIP(14), FromDIP(14), sz.x - FromDIP(28), sz.y - FromDIP(28));
            dc.SetPen(wxPen(wxColour(255, 140, 200), 2, wxPENSTYLE_SHORT_DASH));
            dc.SetBrush(*wxTRANSPARENT_BRUSH);
            dc.DrawRoundedRectangle(r, 18);
            wxFont f = GetFont();
            f.SetPointSize(f.GetPointSize() + 3);
            dc.SetFont(f);
            dc.SetTextForeground(wxColour(236, 190, 255));
            dc.DrawLabel(placeholder_, r, wxALIGN_CENTER);
        }
        else {
            if (dirty_ || cacheSize_ != sz) Rebuild(sz);
            for (size_t i = 0; i < bmps_.size(); ++i) {
                dc.SetPen(wxPen(wxColour(255, 140, 200), 1));
                dc.SetBrush(wxBrush(wxColour(26, 16, 52)));
                dc.DrawRoundedRectangle(cells_[i], 10);
                if (bmps_[i].IsOk()) dc.DrawBitmap(bmps_[i], pos_[i], false);
            }
            dc.SetFont(GetFont());
            for (size_t i = 0; i < captions_.size() && i < cells_.size(); ++i) {
                const wxRect& c = cells_[i];
                DrawPill(dc, captions_[i], wxPoint(c.x + FromDIP(8), c.y + FromDIP(8)),
                    wxColour(30, 20, 60), wxColour(255, 230, 250), wxColour(255, 140, 200),
                    c.width - FromDIP(40));
            }
            DrawPalettePills(dc);
        }

        if (!overlay_.empty()) {
            wxFont f = GetFont();
            f.MakeBold();
            f.SetPointSize(f.GetPointSize() + 1);
            dc.SetFont(f);
            DrawPill(dc, overlay_, wxPoint(FromDIP(16), FromDIP(16)), wxColour(30, 16, 56), wxColour(255, 236, 130),
                wxColour(255, 112, 180));
        }
    }

    std::vector<cv::Mat> images_;
    std::vector<wxString> captions_;
    std::vector<wxRect> cells_;
    std::vector<wxBitmap> bmps_;
    std::vector<wxPoint> pos_;
    wxSize cacheSize_;
    wxString placeholder_, overlay_;
    int cols_ = 1, rows_ = 0, pal_ = 0, hover_ = -1;
    bool dirty_ = true, live_ = false;
};

// ============================================================================
//  Header panel (candy gradient banner + Load model button)
// ============================================================================
class HeaderPanel : public wxPanel {
public:
    explicit HeaderPanel(wxWindow* parent) : wxPanel(parent) {
        SetBackgroundStyle(wxBG_STYLE_PAINT);
        SetMinSize(wxSize(-1, FromDIP(78)));
        Bind(wxEVT_PAINT, &HeaderPanel::OnPaint, this);
        Bind(wxEVT_SIZE, [this](wxSizeEvent& e) { Refresh(); e.Skip(); });
        Bind(wxEVT_MOTION, &HeaderPanel::OnMove, this);
        Bind(wxEVT_LEAVE_WINDOW, &HeaderPanel::OnLeave, this);
        Bind(wxEVT_LEFT_DOWN, &HeaderPanel::OnDown, this);
        Bind(wxEVT_LEFT_UP, &HeaderPanel::OnUp, this);
        Bind(wxEVT_MOUSE_CAPTURE_LOST, [this](wxMouseCaptureLostEvent&) { down_ = false; Refresh(false); });
    }
    void SetModelInfo(const wxString& s) { info_ = s; Refresh(); }

private:
    wxRect ButtonRect() const {
        wxSize sz = GetClientSize();
        int w = FromDIP(190), h = FromDIP(38);
        return wxRect(sz.x - w - FromDIP(24), (sz.y - h) / 2, w, h);
    }
    void OnMove(wxMouseEvent& e) {
        bool h = ButtonRect().Contains(e.GetPosition());
        if (h != hover_) {
            hover_ = h;
            SetCursor(wxCursor(h ? wxCURSOR_HAND : wxCURSOR_ARROW));
            Refresh(false);
        }
    }
    void OnLeave(wxMouseEvent&) {
        hover_ = false;
        SetCursor(wxCursor(wxCURSOR_ARROW));
        Refresh(false);
    }
    void OnDown(wxMouseEvent& e) {
        if (ButtonRect().Contains(e.GetPosition())) {
            down_ = true;
            CaptureMouse();
            Refresh(false);
        }
    }
    void OnUp(wxMouseEvent& e) {
        if (!down_) return;
        down_ = false;
        if (HasCapture()) ReleaseMouse();
        Refresh(false);
        if (ButtonRect().Contains(e.GetPosition())) {
            wxCommandEvent ev(wxEVT_BUTTON, ID_LOAD_MODEL);
            ev.SetEventObject(this);
            GetEventHandler()->ProcessEvent(ev);
        }
    }

    void OnPaint(wxPaintEvent&) {
        wxAutoBufferedPaintDC dc(this);
        wxSize sz = GetClientSize();
        int half = sz.x / 2;
        dc.GradientFillLinear(wxRect(0, 0, half, sz.y), wxColour(255, 94, 170), wxColour(160, 96, 235), wxEAST);
        dc.GradientFillLinear(wxRect(half, 0, sz.x - half, sz.y), wxColour(160, 96, 235), wxColour(60, 190, 240), wxEAST);
        int bar = FromDIP(4);
        dc.GradientFillLinear(wxRect(0, sz.y - bar, half, bar), wxColour(255, 224, 102), wxColour(255, 112, 160), wxEAST);
        dc.GradientFillLinear(wxRect(half, sz.y - bar, sz.x - half, bar), wxColour(255, 112, 160), wxColour(120, 240, 200), wxEAST);

        wxFont f = GetFont();
        f.SetPointSize(f.GetPointSize() + 9);
        f.MakeBold();
        dc.SetFont(f);
        dc.SetTextForeground(*wxWHITE);
        dc.DrawText(MakersTitle(), FromDIP(22), FromDIP(10));

        dc.SetFont(GetFont());
        dc.SetTextForeground(wxColour(255, 240, 252));
        dc.DrawText(kAppTitle, FromDIP(24), FromDIP(46));

        wxRect b = ButtonRect();
        wxColour fill = down_ ? wxColour(255, 214, 236) : hover_ ? wxColour(255, 238, 248) : wxColour(255, 255, 255);
        dc.SetPen(wxPen(wxColour(255, 224, 102), 3));
        dc.SetBrush(wxBrush(fill));
        dc.DrawRoundedRectangle(b, b.height / 2.0);

        wxFont bf = GetFont();
        bf.MakeBold();
        dc.SetFont(bf);
        dc.SetTextForeground(wxColour(120, 52, 200));
        wxString label = "Load model (ONNX)";
        wxSize te = dc.GetTextExtent(label);
        wxBitmap ic = wxArtProvider::GetBitmapBundle(wxART_FILE_OPEN, wxART_BUTTON).GetBitmapFor(this);
        int gap = ic.IsOk() ? FromDIP(10) : 0;
        int iw = ic.IsOk() ? ic.GetWidth() : 0;
        int yOff = down_ ? 1 : 0;
        int x = b.x + (b.width - (iw + gap + te.x)) / 2 + yOff;
        if (ic.IsOk()) dc.DrawBitmap(ic, x, b.y + (b.height - ic.GetHeight()) / 2 + yOff, true);
        dc.DrawText(label, x + iw + gap, b.y + (b.height - te.y) / 2 + yOff);

        if (!info_.empty()) {
            dc.SetFont(GetFont());
            dc.SetTextForeground(*wxWHITE);
            wxString t = wxControl::Ellipsize(info_, dc, wxELLIPSIZE_END, std::max(100, b.x - FromDIP(480)));
            wxSize ext = dc.GetTextExtent(t);
            dc.DrawText(t, b.x - ext.x - FromDIP(24), (sz.y - ext.y) / 2);
        }
    }
    wxString info_;
    bool hover_ = false, down_ = false;
};

// ============================================================================
//  Splash / loading screen
// ============================================================================
class SplashFrame : public wxFrame {
public:
    SplashFrame()
        : wxFrame(nullptr, wxID_ANY, "Loading", wxDefaultPosition, wxDefaultSize,
            wxFRAME_NO_TASKBAR | wxSTAY_ON_TOP | wxBORDER_NONE) {
        SetBackgroundStyle(wxBG_STYLE_PAINT);
        SetClientSize(FromDIP(wxSize(700, 400)));
        CentreOnScreen();
        Bind(wxEVT_PAINT, &SplashFrame::OnPaint, this);
        Bind(wxEVT_CLOSE_WINDOW, [](wxCloseEvent& e) { if (e.CanVeto()) e.Veto(); else e.Skip(); });
        timer_.SetOwner(this);
        Bind(wxEVT_TIMER, &SplashFrame::OnTimer, this);
        timer_.Start(30);
    }
    void SetTarget(double pct, const wxString& s) { target_ = pct; status_ = s; }
    double Progress() const { return progress_; }

private:
    void OnTimer(wxTimerEvent&) {
        progress_ += (target_ - progress_) * 0.06;
        if (target_ - progress_ < 0.05) progress_ = target_;
        phase_ += 0.025;
        Refresh(false);
    }
    void OnPaint(wxPaintEvent&) {
        wxAutoBufferedPaintDC dc(this);
        wxSize sz = GetClientSize();
        dc.GradientFillLinear(wxRect(sz), wxColour(40, 18, 84), wxColour(120, 40, 140), wxSOUTH);

        // floating candy bubbles
        static const wxColour cols[8] = { wxColour(255, 112, 180), wxColour(255, 224, 102), wxColour(102, 224, 255),
            wxColour(160, 120, 255), wxColour(140, 255, 200), wxColour(255, 160, 80), wxColour(255, 100, 140),
            wxColour(120, 200, 255) };
        dc.SetPen(*wxTRANSPARENT_PEN);
        for (int i = 0; i < 8; ++i) {
            double a = phase_ * (0.7 + 0.12 * i) + i * 1.3;
            int x = (int)(sz.x * (0.08 + 0.84 * (i / 7.0)));
            int y = (int)(sz.y * 0.5 + std::sin(a) * sz.y * 0.36);
            wxColour c = cols[i];
            dc.SetBrush(wxBrush(wxColour((c.Red() * 2 + 40) / 3, (c.Green() * 2 + 18) / 3, (c.Blue() * 2 + 84) / 3)));
            dc.DrawCircle(x, y, FromDIP(12 + (i % 3) * 7));
        }

        wxFont base = GetFont();
        int bounce = (int)(std::sin(phase_ * 6.0) * FromDIP(7));
        wxFont big = base;
        big.SetPointSize(base.GetPointSize() + 30);
        dc.SetFont(big);
        dc.SetTextForeground(*wxWHITE);
        dc.DrawLabel(wxString::FromUTF8("\xF0\x9F\x93\x9F"), wxRect(0, FromDIP(48) + bounce, sz.x, FromDIP(90)), wxALIGN_CENTER);

        wxFont title = base;
        title.SetPointSize(base.GetPointSize() + 11);
        title.MakeBold();
        dc.SetFont(title);
        dc.DrawLabel(MakersTitle(), wxRect(0, FromDIP(150), sz.x, FromDIP(40)), wxALIGN_CENTER);

        wxFont sub = base;
        sub.SetPointSize(base.GetPointSize() + 2);
        dc.SetFont(sub);
        dc.SetTextForeground(wxColour(255, 214, 240));
        dc.DrawLabel(kAppTitle, wxRect(0, FromDIP(194), sz.x, FromDIP(28)), wxALIGN_CENTER);

        int bx = FromDIP(70), bw = sz.x - 2 * bx, bh = FromDIP(12), by = sz.y - FromDIP(110);
        dc.SetBrush(wxBrush(wxColour(70, 40, 110)));
        dc.DrawRoundedRectangle(bx, by, bw, bh, bh / 2.0);
        int fw = (int)(bw * progress_ / 100.0);
        if (fw > 2) {
            wxRect fill(bx, by, fw, bh);
            dc.GradientFillLinear(fill, wxColour(255, 112, 180), wxColour(255, 224, 102), wxEAST);
            wxDCClipper clip(dc, fill);
            int sx = bx + (int)(std::fmod(phase_, 1.0) * (bw + 80)) - 40;
            dc.GradientFillLinear(wxRect(sx - 20, by, 20, bh), wxColour(255, 224, 102), wxColour(255, 255, 255), wxEAST);
            dc.GradientFillLinear(wxRect(sx, by, 20, bh), wxColour(255, 255, 255), wxColour(255, 224, 102), wxEAST);
        }
        dc.SetFont(base);
        dc.SetTextForeground(wxColour(255, 230, 250));
        dc.DrawText(status_, bx, by + bh + FromDIP(10));
        wxString pct = wxString::Format("%d%%", (int)std::lround(progress_));
        dc.DrawText(pct, bx + bw - dc.GetTextExtent(pct).x, by + bh + FromDIP(10));

        wxFont footFont = base;
        footFont.SetPointSize(std::max(7, base.GetPointSize() - 1));
        dc.SetFont(footFont);
        dc.SetTextForeground(wxColour(190, 160, 230));
        wxString foot = wxString::Format("wxWidgets %s   |   ONNX Runtime %s   |   OpenCV %s", wxVERSION_NUM_DOT_STRING,
            OrtGetApiBase()->GetVersionString(), CV_VERSION);
        dc.DrawLabel(foot, wxRect(0, sz.y - FromDIP(34), sz.x, FromDIP(24)), wxALIGN_CENTER);
    }
    wxTimer timer_;
    double progress_ = 0, target_ = 0, phase_ = 0;
    wxString status_ = "Starting...";
};

// ============================================================================
//  Main frame
// ============================================================================
class MainFrame : public wxFrame {
public:
    MainFrame() : wxFrame(nullptr, wxID_ANY, kAppTitle, wxDefaultPosition, wxSize(1400, 860)),
        debounce_(this, ID_DEBOUNCE), rng_(std::random_device{}()) {
        BuildUI();
        BindEvents();
        SyncSettings();
        UpdateButtons();
        SetMinSize(wxSize(FromDIP(1000), FromDIP(660)));
    }

    FaceParser& Engine() { return engine_; }
    bool UseGpu() const { return chkGpu_ && chkGpu_->GetValue(); }

    void OnStartupModel(bool ok, const std::string& err, const wxString& path) {
        if (ok) {
            modelPath_ = path;
            AnnounceModel();
        }
        else {
            RefreshModelInfo();
            if (!path.empty())
                SetStatusText("Could not load default model: " + wxString::FromUTF8(err.c_str()), 0);
            else
                SetStatusText(wxString("No default model (") + kDefaultModel + ") found - use 'Load model (ONNX)'", 0);
        }
        CallAfter([this] { Rescan(); });
    }

private:
    static const int kUiFontPt = 10;

    static void ApplyFontSize(wxWindow* w, int pt) {
        wxFont f = w->GetFont();
        f.SetPointSize(pt);
        w->SetFont(f);
        for (wxWindow* c : w->GetChildren()) ApplyFontSize(c, pt);
    }

    wxButton* MakeBtn(wxWindow* p, int id, const wxString& label, const wxArtID& art) {
        auto* b = new wxButton(p, id, label);
        wxBitmapBundle bb = wxArtProvider::GetBitmapBundle(art, wxART_BUTTON);
        if (bb.IsOk()) b->SetBitmap(bb);
        b->SetMinSize(wxSize(-1, FromDIP(34)));
        return b;
    }

    wxPanel* MakePage(wxNotebook* nb, wxBoxSizer*& bar, wxStaticText*& info, const wxString& infoText) {
        auto* page = new wxPanel(nb);
        page->SetBackgroundColour(wxColour(255, 248, 253));
        auto* v = new wxBoxSizer(wxVERTICAL);
        bar = new wxBoxSizer(wxHORIZONTAL);
        page->SetSizer(v);
        info = new wxStaticText(page, wxID_ANY, infoText, wxDefaultPosition, wxDefaultSize, wxST_ELLIPSIZE_MIDDLE);
        v->Add(bar, 0, wxEXPAND | wxALL, FromDIP(10));
        return page;
    }

    void BuildUI() {
        const wxColour bg(255, 244, 251);
        SetBackgroundColour(bg);
        auto* root = new wxPanel(this);
        root->SetBackgroundColour(bg);
        auto* rootSizer = new wxBoxSizer(wxVERTICAL);
        header_ = new HeaderPanel(root);
        rootSizer->Add(header_, 0, wxEXPAND);

        auto* body = new wxBoxSizer(wxHORIZONTAL);
        body->Add(BuildSidebar(root), 0, wxEXPAND | wxALL, FromDIP(10));

        nb_ = new wxNotebook(root, wxID_ANY);
        BuildImagePage();
        BuildVideoPage();
        BuildWebcamPage();
        BuildFolderPage();
        body->Add(nb_, 1, wxEXPAND | wxTOP | wxRIGHT | wxBOTTOM, FromDIP(10));
        rootSizer->Add(body, 1, wxEXPAND);
        root->SetSizer(rootSizer);

        auto* fs = new wxBoxSizer(wxVERTICAL);
        fs->Add(root, 1, wxEXPAND);
        SetSizer(fs);

        CreateStatusBar(5);
        int widths[5] = { -1, FromDIP(360), FromDIP(120), FromDIP(150), FromDIP(110) };
        SetStatusWidths(5, widths);
        SetStatusText("Ready", 0);
        SetStatusText("Model: -", 1);
        SetStatusText("Mode: Image", 2);
        SetStatusText("Inference: -", 3);
        SetStatusText("FPS: -", 4);

        ApplyFontSize(this, kUiFontPt);
        Layout();
    }

    wxSizer* BuildSidebar(wxWindow* parent) {
        auto* panel = new wxScrolledWindow(parent);
        panel->SetScrollRate(0, FromDIP(10));
        panel->SetBackgroundColour(wxColour(255, 244, 251));
        panel->SetMinSize(wxSize(FromDIP(330), -1));
        auto* s = new wxBoxSizer(wxVERTICAL);

        // --- model card
        auto* mb = new wxStaticBoxSizer(wxVERTICAL, panel, "Model");
        modelLbl_ = new wxStaticText(mb->GetStaticBox(), wxID_ANY, "No model loaded");
        mb->Add(modelLbl_, 0, wxEXPAND | wxALL, FromDIP(8));
        chkGpu_ = new wxCheckBox(mb->GetStaticBox(), ID_CHK_GPU, "Try GPU (CUDA), fall back to CPU");
        chkGpu_->SetValue(true);
        mb->Add(chkGpu_, 0, wxEXPAND | wxLEFT | wxRIGHT | wxBOTTOM, FromDIP(8));
        s->Add(mb, 0, wxEXPAND | wxBOTTOM, FromDIP(10));

        // --- display settings
        auto* sbx = new wxStaticBoxSizer(wxVERTICAL, panel, "Display");
        wxWindow* sb = sbx->GetStaticBox();
        {
            auto* row = new wxBoxSizer(wxHORIZONTAL);
            auto* l = new wxStaticText(sb, wxID_ANY, "Mask transparency");
            lblAlpha_ = new wxStaticText(sb, wxID_ANY, "0.50", wxDefaultPosition, wxSize(FromDIP(46), -1),
                wxALIGN_RIGHT | wxST_NO_AUTORESIZE);
            wxFont bf = lblAlpha_->GetFont();
            bf.MakeBold();
            lblAlpha_->SetFont(bf);
            lblAlpha_->SetForegroundColour(wxColour(220, 40, 140));
            row->Add(l, 1, wxALIGN_CENTER_VERTICAL);
            row->Add(lblAlpha_, 0, wxALIGN_CENTER_VERTICAL);
            slAlpha_ = new wxSlider(sb, ID_SL_ALPHA, 50, 0, 100);
            slAlpha_->SetToolTip("Blend weight of the colour mask (1.00 = solid colours)");
            sbx->Add(row, 0, wxEXPAND | wxLEFT | wxRIGHT | wxTOP, FromDIP(8));
            sbx->Add(slAlpha_, 0, wxEXPAND | wxLEFT | wxRIGHT | wxBOTTOM, FromDIP(8));
        }
        s->Add(sbx, 0, wxEXPAND | wxBOTTOM, FromDIP(10));

        // --- preprocessing
        auto* pb = new wxStaticBoxSizer(wxVERTICAL, panel, "Preprocessing");
        wxWindow* pw = pb->GetStaticBox();
        auto* grid = new wxFlexGridSizer(2, FromDIP(6), FromDIP(8));
        grid->AddGrowableCol(1, 1);
        grid->Add(new wxStaticText(pw, wxID_ANY, "Mean / Std"), 0, wxALIGN_CENTER_VERTICAL);
        wxString ms[] = { "None", "ImageNet", "All 0.5 / 0.5" };
        chMean_ = new wxChoice(pw, ID_CH_MEAN, wxDefaultPosition, wxDefaultSize, 3, ms);
        chMean_->SetSelection(0);
        chMean_->SetToolTip("None: no mean/std\nImageNet: mean 0.485,0.456,0.406 / std 0.229,0.224,0.225\nAll 0.5: mean 0.5 / std 0.5 (-> [-1,1] when Normalize is on)");
        grid->Add(chMean_, 1, wxEXPAND);
        grid->Add(new wxStaticText(pw, wxID_ANY, "Channel order"), 0, wxALIGN_CENTER_VERTICAL);
        wxString od[] = { "BGR", "RGB" };
        chOrder_ = new wxChoice(pw, ID_CH_ORDER, wxDefaultPosition, wxDefaultSize, 2, od);
        chOrder_->SetSelection(1);  // RGB = what the original CLI code does
        grid->Add(chOrder_, 1, wxEXPAND);
        pb->Add(grid, 0, wxEXPAND | wxALL, FromDIP(8));
        chkNorm_ = new wxCheckBox(pw, ID_CHK_NORM, "Normalize (/255)");
        chkNorm_->SetValue(false);
        pb->Add(chkNorm_, 0, wxLEFT | wxRIGHT, FromDIP(8));
        auto* reset = MakeBtn(pw, ID_SL_RESET, "Reset defaults", wxART_UNDO);
        pb->Add(reset, 0, wxALIGN_RIGHT | wxALL, FromDIP(8));
        s->Add(pb, 0, wxEXPAND | wxBOTTOM, FromDIP(10));

        // --- detections card
        auto* db = new wxStaticBoxSizer(wxVERTICAL, panel, "Face parts found");
        wxWindow* dbw = db->GetStaticBox();
        detList_ = new wxListCtrl(dbw, wxID_ANY, wxDefaultPosition, wxSize(-1, FromDIP(240)), wxLC_REPORT | wxLC_SINGLE_SEL);
        detList_->InsertColumn(0, "Class", wxLIST_FORMAT_LEFT, FromDIP(170));
        detList_->InsertColumn(1, "Area", wxLIST_FORMAT_LEFT, FromDIP(80));
        detCount_ = new wxStaticText(dbw, wxID_ANY, "Classes: 0");
        db->Add(detList_, 1, wxEXPAND | wxALL, FromDIP(6));
        db->Add(detCount_, 0, wxLEFT | wxRIGHT | wxBOTTOM, FromDIP(8));
        s->Add(db, 1, wxEXPAND);

        panel->SetSizer(s);
        auto* wrap = new wxBoxSizer(wxVERTICAL);
        wrap->Add(panel, 1, wxEXPAND);
        return wrap;
    }

    void BuildImagePage() {
        wxBoxSizer* bar;
        auto* page = MakePage(nb_, bar, imgInfo_, "No image loaded");
        bar->Add(MakeBtn(page, ID_IMG_OPEN, "Select image", wxART_FILE_OPEN), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_IMG_CLEAR, "Clear", wxART_DELETE), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_IMG_SAVE, "Save result", wxART_FILE_SAVE), 0, wxRIGHT, FromDIP(8));
        bar->Add(imgInfo_, 1, wxALIGN_CENTER_VERTICAL | wxLEFT, FromDIP(8));
        imgCanvas_ = new ViewCanvas(page, "Select an image to run face parsing");
        page->GetSizer()->Add(imgCanvas_, 1, wxEXPAND | wxLEFT | wxRIGHT | wxBOTTOM, FromDIP(10));
        nb_->AddPage(page, "Image");
    }

    void BuildVideoPage() {
        wxBoxSizer* bar;
        auto* page = MakePage(nb_, bar, vidInfo_, "No video loaded");
        bar->Add(MakeBtn(page, ID_VID_OPEN, "Select video", wxART_FILE_OPEN), 0, wxRIGHT, FromDIP(8));
        btnVidPlay_ = MakeBtn(page, ID_VID_PLAY, "Play", wxART_GO_FORWARD);
        bar->Add(btnVidPlay_, 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_VID_STOP, "Stop", wxART_CROSS_MARK), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_VID_CLEAR, "Clear", wxART_DELETE), 0, wxRIGHT, FromDIP(8));
        bar->Add(vidInfo_, 1, wxALIGN_CENTER_VERTICAL | wxLEFT, FromDIP(8));
        vidCanvas_ = new ViewCanvas(page, "Select a video to start live face parsing", true);
        page->GetSizer()->Add(vidCanvas_, 1, wxEXPAND | wxLEFT | wxRIGHT | wxBOTTOM, FromDIP(10));
        nb_->AddPage(page, "Video");
    }

    void BuildWebcamPage() {
        wxBoxSizer* bar;
        auto* page = MakePage(nb_, bar, camInfo_, "Scanning cameras...");
        bar->Add(MakeBtn(page, ID_CAM_START, "Start webcam", wxART_GO_FORWARD), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_CAM_SWAP, "Swap cam", wxART_REDO), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_CAM_STOP, "Stop", wxART_CROSS_MARK), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_CAM_CLEAR, "Clear", wxART_DELETE), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_CAM_CAPTURE, "Capture", wxART_FILE_SAVE_AS), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_CAM_RESCAN, "Rescan", wxART_FIND), 0, wxRIGHT, FromDIP(8));
        bar->Add(camInfo_, 1, wxALIGN_CENTER_VERTICAL | wxLEFT, FromDIP(8));
        camCanvas_ = new ViewCanvas(page, "Press 'Start webcam' for live face parsing", true);
        page->GetSizer()->Add(camCanvas_, 1, wxEXPAND | wxLEFT | wxRIGHT | wxBOTTOM, FromDIP(10));
        nb_->AddPage(page, "Webcam");
    }

    void BuildFolderPage() {
        wxBoxSizer* bar;
        auto* page = MakePage(nb_, bar, dirInfo_, "No folder selected");
        bar->Add(MakeBtn(page, ID_DIR_OPEN, "Select folder", wxART_FOLDER_OPEN), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_DIR_SHUFFLE, "Shuffle 4 Images", wxART_REDO), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_DIR_CLEAR, "Clear", wxART_DELETE), 0, wxRIGHT, FromDIP(8));
        bar->Add(MakeBtn(page, ID_DIR_SAVE, "Save result", wxART_FILE_SAVE), 0, wxRIGHT, FromDIP(8));
        bar->Add(dirInfo_, 1, wxALIGN_CENTER_VERTICAL | wxLEFT, FromDIP(8));
        dirCanvas_ = new ViewCanvas(page, "Select a folder - 4 random images are parsed\nand shown in a 2 x 2 grid");
        page->GetSizer()->Add(dirCanvas_, 1, wxEXPAND | wxLEFT | wxRIGHT | wxBOTTOM, FromDIP(10));
        nb_->AddPage(page, "Folder");
    }

    void BindEvents() {
        Bind(wxEVT_CLOSE_WINDOW, &MainFrame::OnClose, this);
        Bind(wxEVT_BUTTON, &MainFrame::OnLoadModel, this, ID_LOAD_MODEL);
        Bind(wxEVT_CHECKBOX, &MainFrame::OnGpuToggle, this, ID_CHK_GPU);
        Bind(wxEVT_BUTTON, &MainFrame::OnImgOpen, this, ID_IMG_OPEN);
        Bind(wxEVT_BUTTON, &MainFrame::OnImgClear, this, ID_IMG_CLEAR);
        Bind(wxEVT_BUTTON, &MainFrame::OnImgSave, this, ID_IMG_SAVE);
        Bind(wxEVT_BUTTON, &MainFrame::OnVidOpen, this, ID_VID_OPEN);
        Bind(wxEVT_BUTTON, &MainFrame::OnVidPlay, this, ID_VID_PLAY);
        Bind(wxEVT_BUTTON, &MainFrame::OnVidStop, this, ID_VID_STOP);
        Bind(wxEVT_BUTTON, &MainFrame::OnVidClear, this, ID_VID_CLEAR);
        Bind(wxEVT_BUTTON, &MainFrame::OnCamStart, this, ID_CAM_START);
        Bind(wxEVT_BUTTON, &MainFrame::OnCamSwap, this, ID_CAM_SWAP);
        Bind(wxEVT_BUTTON, &MainFrame::OnCamStop, this, ID_CAM_STOP);
        Bind(wxEVT_BUTTON, &MainFrame::OnCamClear, this, ID_CAM_CLEAR);
        Bind(wxEVT_BUTTON, &MainFrame::OnCamCapture, this, ID_CAM_CAPTURE);
        Bind(wxEVT_BUTTON, [this](wxCommandEvent&) { Rescan(); }, ID_CAM_RESCAN);
        Bind(wxEVT_BUTTON, &MainFrame::OnDirOpen, this, ID_DIR_OPEN);
        Bind(wxEVT_BUTTON, [this](wxCommandEvent&) { ShuffleFour(); }, ID_DIR_SHUFFLE);
        Bind(wxEVT_BUTTON, &MainFrame::OnDirClear, this, ID_DIR_CLEAR);
        Bind(wxEVT_BUTTON, &MainFrame::OnDirSave, this, ID_DIR_SAVE);
        Bind(wxEVT_BUTTON, &MainFrame::OnResetDefaults, this, ID_SL_RESET);
        Bind(wxEVT_BUTTON, &MainFrame::OnPalette, this, ID_PAL0, ID_PAL2);
        Bind(wxEVT_SLIDER, &MainFrame::OnAlpha, this, ID_SL_ALPHA);
        Bind(wxEVT_CHOICE, &MainFrame::OnPreChange, this, ID_CH_MEAN);
        Bind(wxEVT_CHOICE, &MainFrame::OnPreChange, this, ID_CH_ORDER);
        Bind(wxEVT_CHECKBOX, &MainFrame::OnPreChange, this, ID_CHK_NORM);
        Bind(wxEVT_TIMER, &MainFrame::OnDebounce, this, ID_DEBOUNCE);
        nb_->Bind(wxEVT_NOTEBOOK_PAGE_CHANGED, &MainFrame::OnPageChanged, this);
    }

    // ---------------------------------------------------------------- misc helpers
    bool RequireModel() {
        if (engine_.Loaded()) return true;
        wxMessageBox("Please load an ONNX face-parsing model first\n(button 'Load model (ONNX)' in the header).",
            "No model", wxOK | wxICON_INFORMATION, this);
        return false;
    }

    void RefreshModelInfo() {
        if (!engine_.Loaded()) {
            header_->SetModelInfo("");
            modelLbl_->SetLabel("No model loaded");
            SetStatusText("Model: -", 1);
            return;
        }
        wxString line = wxString::Format("%s  |  %dx%d  |  %d classes", engine_.ModelName(), engine_.InputW(),
            engine_.InputH(), engine_.NumClasses());
        wxString be = wxString::FromUTF8(engine_.Provider().c_str());
        wxString txt = wxString::Format("%s\nInput: %d x %d (%s)\nClasses: %d\nBackend: ONNX Runtime (%s)",
            engine_.ModelName(), engine_.InputW(), engine_.InputH(), engine_.InputIsNCHW() ? "NCHW" : "NHWC",
            engine_.NumClasses(), be);
        if (!engine_.GpuNote().empty()) txt += "\nGPU not used: " + wxString::FromUTF8(engine_.GpuNote().c_str());
        modelLbl_->SetLabel(txt);
        modelLbl_->Wrap(FromDIP(290));
        header_->SetModelInfo(line + "  |  " + be);
        SetStatusText(line + " | " + be, 1);
        Layout();
    }

    void SyncSettings() {
        settings_.alpha = slAlpha_->GetValue() / 100.f;
        settings_.meanStd = chMean_->GetSelection();
        settings_.normalize = chkNorm_->GetValue();
        settings_.order = chOrder_->GetSelection();
        lblAlpha_->SetLabel(wxString::Format("%.2f", slAlpha_->GetValue() / 100.0));
    }

    void MarkStale(bool reinfer) {
        imgStale_ = dirStale_ = true;
        if (reinfer) imgReinfer_ = dirReinfer_ = true;
    }

    void UpdateDetList(const DetSummary& d) {
        const int pal = settings_.palette;
        lastSummary_ = d;
        detList_->Freeze();
        detList_->DeleteAllItems();
        int n = std::min<int>((int)d.size(), 200);
        for (int i = 0; i < n; ++i) {
            long idx = detList_->InsertItem(i, wxString::FromUTF8(engine_.NameOf(d[i].first).c_str()));
            detList_->SetItem(idx, 1, wxString::Format("%.1f%%", d[i].second));
            cv::Scalar c = engine_.ColorOf(d[i].first, pal);
            detList_->SetItemBackgroundColour(idx, ToWx(c));
            detList_->SetItemTextColour(idx, Luma(c) > 140 ? *wxBLACK : *wxWHITE);
        }
        detList_->Thaw();
        detCount_->SetLabel(wxString::Format("Classes: %d", (int)d.size()));
    }

    void UpdateButtons() {
        FindWindow(ID_IMG_CLEAR)->Enable(!imgSrc_.empty());
        FindWindow(ID_IMG_SAVE)->Enable(!imgResult_.empty());

        const bool vRun = worker_ && !streamIsCam_;
        btnVidPlay_->SetLabel((vRun && !streamPaused_) ? "Pause" : "Play");
        btnVidPlay_->Enable(!videoPath_.empty());
        FindWindow(ID_VID_STOP)->Enable(vRun);
        FindWindow(ID_VID_CLEAR)->Enable(!videoPath_.empty() || vidCanvas_->HasImages());

        const bool cRun = worker_ && streamIsCam_;
        FindWindow(ID_CAM_START)->Enable(!cRun && !scanning_);
        FindWindow(ID_CAM_SWAP)->Enable(cameras_.size() > 1 && !scanning_);
        FindWindow(ID_CAM_STOP)->Enable(cRun);
        FindWindow(ID_CAM_CLEAR)->Enable(cRun || camCanvas_->HasImages());
        FindWindow(ID_CAM_CAPTURE)->Enable(!lastCamFrame_.empty());
        FindWindow(ID_CAM_RESCAN)->Enable(!scanning_);

        FindWindow(ID_DIR_SHUFFLE)->Enable(!dirFiles_.empty());
        FindWindow(ID_DIR_CLEAR)->Enable(!dirFiles_.empty() || !dirResults_.empty());
        FindWindow(ID_DIR_SAVE)->Enable(!dirResults_.empty());
    }

    void UpdateCamLabel() {
        if (scanning_) camInfo_->SetLabel("Scanning cameras...");
        else if (cameras_.empty()) camInfo_->SetLabel("No webcam found - plug one in and press Rescan");
        else
            camInfo_->SetLabel(wxString::Format("Camera %d of %d  (device index %d)", camPos_ + 1,
                (int)cameras_.size(), cameras_[camPos_]));
    }

    // ---------------------------------------------------------------- model
    bool ReloadModel(const wxString& path, const wxString& title) {
        StopStream();
        std::string err;
        bool ok;
        {
            wxBusyInfo busy(wxBusyInfoFlags().Parent(this).Title(title).Text("Loading " + wxFileName(path).GetFullName() + " ...")
                .Foreground(*wxWHITE).Background(wxColour(200, 70, 160)));
            wxYield();
            wxBusyCursor bc;
            ok = engine_.Load(path, err, chkGpu_->GetValue());
        }
        if (!ok) {
            wxMessageBox("Failed to load model:\n" + wxString::FromUTF8(err.c_str()), "Model error", wxOK | wxICON_ERROR, this);
            return false;
        }
        modelPath_ = path;
        AnnounceModel();
        imgLabels_.release();
        dirLabels_.clear();
        MarkStale(true);
        RefreshCurrentPage();
        UpdateButtons();
        return true;
    }

    void OnLoadModel(wxCommandEvent&) {
        wxFileDialog dlg(this, "Select ONNX segmentation model", lastDir_, "", "ONNX model (*.onnx)|*.onnx|All files|*.*",
            wxFD_OPEN | wxFD_FILE_MUST_EXIST);
        if (dlg.ShowModal() != wxID_OK) return;
        lastDir_ = wxFileName(dlg.GetPath()).GetPath();
        ReloadModel(dlg.GetPath(), "Loading model");
    }

    void AnnounceModel() {
        RefreshModelInfo();
        wxString msg = "Model loaded: " + engine_.ModelName() + "  [" + wxString::FromUTF8(engine_.Provider().c_str()) + "]";
        if (!engine_.GpuNote().empty()) {
            msg += "   -   GPU not used: " + wxString::FromUTF8(engine_.GpuNote().c_str());
            std::fprintf(stderr, "[GPU] %s\n", engine_.GpuNote().c_str());
        }
        SetStatusText(msg, 0);
    }

    void OnGpuToggle(wxCommandEvent&) {
        if (modelPath_.empty() || !engine_.Loaded()) return;
        ReloadModel(modelPath_, "Switching device");
    }

    // ---------------------------------------------------------------- settings
    void OnAlpha(wxCommandEvent&) {
        SyncSettings();
        MarkStale(false);
        debounce_.StartOnce(120);
    }
    void OnPreChange(wxCommandEvent&) {
        SyncSettings();
        MarkStale(true);
        debounce_.StartOnce(200);
    }
    void OnPalette(wxCommandEvent& e) {
        int p = std::clamp(e.GetId() - ID_PAL0, 0, FaceParser::kPalettes - 1);
        settings_.palette = p;
        for (ViewCanvas* c : { imgCanvas_, vidCanvas_, camCanvas_, dirCanvas_ }) c->SetPalette(p);
        SetStatusText(wxString("Palette: ") + FaceParser::PaletteName(p), 0);
        MarkStale(false);
        RefreshCurrentPage();
        if (!lastSummary_.empty()) UpdateDetList(lastSummary_);
    }
    void OnResetDefaults(wxCommandEvent&) {
        slAlpha_->SetValue(50);
        chMean_->SetSelection(0);
        chkNorm_->SetValue(false);
        chOrder_->SetSelection(1);
        SyncSettings();
        MarkStale(true);
        RefreshCurrentPage();
    }
    void OnDebounce(wxTimerEvent&) { RefreshCurrentPage(); }

    void RefreshCurrentPage() {
        int p = nb_->GetSelection();
        if (p == 0 && imgStale_ && !imgSrc_.empty()) RunImage();
        if (p == 3 && dirStale_ && !dirSrc_.empty()) RunFolder();
    }

    void OnPageChanged(wxBookCtrlEvent& e) {
        StopStream();
        static const char* names[] = { "Image", "Video", "Webcam", "Folder" };
        int p = nb_->GetSelection();
        if (p >= 0 && p < 4) SetStatusText(wxString("Mode: ") + names[p], 2);
        SetStatusText("FPS: -", 4);
        RefreshCurrentPage();
        UpdateButtons();
        e.Skip();
    }

    // ---------------------------------------------------------------- IMAGE
    void OnImgOpen(wxCommandEvent&) {
        if (!RequireModel()) return;
        wxFileDialog dlg(this, "Select image", lastDir_, "",
            "Images|*.jpg;*.jpeg;*.png;*.bmp;*.webp;*.tif;*.tiff|All files|*.*", wxFD_OPEN | wxFD_FILE_MUST_EXIST);
        if (dlg.ShowModal() != wxID_OK) return;
        lastDir_ = wxFileName(dlg.GetPath()).GetPath();
        cv::Mat m = ReadImageFile(dlg.GetPath());
        if (m.empty()) {
            wxMessageBox("Could not read the image.", "Error", wxOK | wxICON_ERROR, this);
            return;
        }
        imgSrc_ = m;
        imgPath_ = dlg.GetPath();
        imgInfo_->SetLabel(wxString::Format("%s   -   %d x %d px", wxFileName(imgPath_).GetFullName(), m.cols, m.rows));
        imgReinfer_ = true;
        RunImage();
    }

    void RunImage() {
        if (imgSrc_.empty() || !engine_.Loaded()) return;
        wxBusyCursor bc;
        wxStopWatch sw;
        if (imgReinfer_ || imgLabels_.empty()) {
            imgLabels_ = engine_.Infer(imgSrc_, settings_.Pre());
            imgReinfer_ = false;
            if (imgLabels_.empty())
                SetStatusText("Inference failed: " + wxString::FromUTF8(engine_.LastError().c_str()), 0);
        }
        long ms = sw.Time();
        imgResult_ = engine_.Render(imgSrc_, imgLabels_, settings_.alpha, settings_.palette);
        imgCanvas_->SetImages({ imgResult_ });
        UpdateDetList(Summarize(imgLabels_));
        if (!imgLabels_.empty()) SetStatusText("Face parsing done", 0);
        SetStatusText(wxString::Format("Inference: %ld ms", ms), 3);
        imgStale_ = false;
        UpdateButtons();
    }

    void OnImgClear(wxCommandEvent&) {
        imgSrc_.release();
        imgResult_.release();
        imgLabels_.release();
        imgCanvas_->Clear();
        imgInfo_->SetLabel("No image loaded");
        UpdateDetList({});
        SetStatusText("Cleared", 0);
        UpdateButtons();
    }

    void OnImgSave(wxCommandEvent&) {
        if (imgResult_.empty()) return;
        wxString def = wxFileName(imgPath_).GetName() + "_parsed.png";
        wxFileDialog dlg(this, "Save result", lastDir_, def,
            "PNG (*.png)|*.png|JPEG (*.jpg)|*.jpg|BMP (*.bmp)|*.bmp", wxFD_SAVE | wxFD_OVERWRITE_PROMPT);
        if (dlg.ShowModal() != wxID_OK) return;
        SaveWithDialogExt(dlg, imgResult_);
    }

    void SaveWithDialogExt(const wxFileDialog& dlg, const cv::Mat& m) {
        wxString path = dlg.GetPath();
        if (wxFileName(path).GetExt().empty()) {
            static const char* ex[] = { ".png", ".jpg", ".bmp" };
            int fi = dlg.GetFilterIndex();
            path += ex[(fi >= 0 && fi < 3) ? fi : 0];
        }
        if (SaveImageFile(path, m)) SetStatusText("Saved: " + path, 0);
        else wxMessageBox("Could not save the file.", "Error", wxOK | wxICON_ERROR, this);
    }

    // ---------------------------------------------------------------- VIDEO
    void OnVidOpen(wxCommandEvent&) {
        if (!RequireModel()) return;
        wxFileDialog dlg(this, "Select video", lastDir_, "",
            "Videos|*.mp4;*.avi;*.mov;*.mkv;*.wmv;*.webm;*.m4v|All files|*.*", wxFD_OPEN | wxFD_FILE_MUST_EXIST);
        if (dlg.ShowModal() != wxID_OK) return;
        lastDir_ = wxFileName(dlg.GetPath()).GetPath();
        videoPath_ = dlg.GetPath();
        vidInfo_->SetLabel(wxFileName(videoPath_).GetFullName());
        StartStream(false);
    }
    void OnVidPlay(wxCommandEvent&) {
        if (videoPath_.empty()) return;
        if (worker_ && !streamIsCam_) {
            streamPaused_ = !streamPaused_;
            worker_->SetPaused(streamPaused_);
            SetStatusText(streamPaused_ ? "Paused" : "Playing", 0);
        }
        else {
            if (!RequireModel()) return;
            StartStream(false);
        }
        UpdateButtons();
    }
    void OnVidStop(wxCommandEvent&) {
        StopStream();
        SetStatusText("Video stopped", 0);
    }
    void OnVidClear(wxCommandEvent&) {
        StopStream();
        videoPath_.clear();
        vidCanvas_->Clear();
        vidInfo_->SetLabel("No video loaded");
        UpdateDetList({});
        SetStatusText("Cleared", 0);
        UpdateButtons();
    }

    // ---------------------------------------------------------------- WEBCAM
    void OnCamStart(wxCommandEvent&) {
        if (!RequireModel()) return;
        if (cameras_.empty()) {
            wxMessageBox("No webcam detected. Connect one and press 'Rescan'.", "Webcam", wxOK | wxICON_INFORMATION, this);
            return;
        }
        StartStream(true);
    }
    void OnCamSwap(wxCommandEvent&) {
        if (cameras_.size() < 2) return;
        bool wasRunning = worker_ && streamIsCam_;
        camPos_ = (camPos_ + 1) % (int)cameras_.size();
        UpdateCamLabel();
        if (wasRunning) StartStream(true);
    }
    void OnCamStop(wxCommandEvent&) {
        StopStream();
        SetStatusText("Webcam stopped", 0);
    }
    void OnCamClear(wxCommandEvent&) {
        StopStream();
        camCanvas_->Clear();
        lastCamFrame_.release();
        UpdateDetList({});
        SetStatusText("Cleared", 0);
        UpdateButtons();
    }
    void OnCamCapture(wxCommandEvent&) {
        if (lastCamFrame_.empty()) return;
        wxFileName dir(wxStandardPaths::Get().GetDocumentsDir(), "");
        dir.AppendDir("FaceParsing-Captures");
        wxFileName::Mkdir(dir.GetPath(), wxS_DIR_DEFAULT, wxPATH_MKDIR_FULL);
        wxFileName fn(dir.GetPath(), wxDateTime::Now().Format("capture_%Y%m%d_%H%M%S") + ".png");
        if (SaveImageFile(fn.GetFullPath(), lastCamFrame_)) SetStatusText("Captured: " + fn.GetFullPath(), 0);
        else wxMessageBox("Could not save the capture.", "Error", wxOK | wxICON_ERROR, this);
    }

    void Rescan() {
        if (scanning_) return;
        StopStream();
        if (scanThread_.joinable()) scanThread_.join();
        scanning_ = true;
        UpdateCamLabel();
        UpdateButtons();
        SetStatusText("Scanning for cameras...", 0);
        scanThread_ = std::thread([this] {
            std::vector<int> found;
            int miss = 0;
            for (int i = 0; i < 8 && miss < 2; ++i) {
                cv::VideoCapture c;
#ifdef _WIN32
                bool ok = c.open(i, cv::CAP_DSHOW);
#else
                bool ok = c.open(i);
#endif
                if (ok) {
                    cv::Mat f;
                    c.read(f);
                    found.push_back(i);
                    miss = 0;
                }
                else {
                    ++miss;
                }
                c.release();
            }
            CallAfter([this, found] {
                cameras_ = found;
                if (camPos_ >= (int)cameras_.size()) camPos_ = 0;
                scanning_ = false;
                UpdateCamLabel();
                UpdateButtons();
                SetStatusText(wxString::Format("Found %d camera(s)", (int)cameras_.size()), 0);
                });
            });
    }

    // ---------------------------------------------------------------- streaming control
    void StartStream(bool isCam) {
        if (!RequireModel()) return;
        StopStream();
        StreamWorker::Source src;
        src.isCam = isCam;
        if (isCam) src.camIndex = cameras_.empty() ? 0 : cameras_[camPos_];
        else src.path = std::string(videoPath_.utf8_str());
        const uint64_t id = ++streamId_;
        streamIsCam_ = isCam;
        streamPaused_ = false;
        listTick_ = 0;
        auto pending = std::make_shared<std::atomic<int>>(0);

        StreamWorker::Callbacks cb;
        cb.onOpen = [this, id](bool ok, wxString info) {
            CallAfter([this, id, ok, info] { HandleStreamOpen(id, ok, info); });
            };
        cb.onPacket = [this, id, pending](std::shared_ptr<Packet> p) {
            CallAfter([this, id, p, pending] {
                pending->fetch_sub(1);
                HandleStreamPacket(id, p);
                });
            };
        cb.onEnd = [this, id](wxString msg) {
            CallAfter([this, id, msg] { HandleStreamEnd(id, msg); });
            };
        worker_ = std::make_unique<StreamWorker>(engine_, settings_, src, cb, pending);
        SetStatusText(isCam ? "Opening webcam..." : "Opening video...", 0);
        UpdateButtons();
    }

    void StopStream() {
        ++streamId_;
        worker_.reset();  // joins the thread
        streamPaused_ = false;
        SetStatusText("FPS: -", 4);
        if (!IsBeingDeleted() && btnVidPlay_) UpdateButtons();
    }

    void HandleStreamOpen(uint64_t id, bool ok, const wxString& info) {
        if (id != streamId_) return;
        if (!ok) {
            worker_.reset();
            wxMessageBox(streamIsCam_ ? "Could not open the webcam. It may be in use by another app."
                : "Could not open the video file.",
                "Error", wxOK | wxICON_ERROR, this);
            SetStatusText("Open failed", 0);
            UpdateButtons();
            return;
        }
        if (streamIsCam_) {
            UpdateCamLabel();
            camInfo_->SetLabel(camInfo_->GetLabel() + "   |   " + info);
        }
        else {
            vidInfo_->SetLabel(wxFileName(videoPath_).GetFullName() + "   |   " + info);
        }
        SetStatusText(streamIsCam_ ? "Webcam running" : "Playing video", 0);
        UpdateButtons();
    }

    void HandleStreamPacket(uint64_t id, const std::shared_ptr<Packet>& p) {
        if (id != streamId_) return;
        ViewCanvas* c = streamIsCam_ ? camCanvas_ : vidCanvas_;
        c->SetOverlay(wxString::Format("FPS %.1f   |   %.0f ms   |   %d classes", p->fps, p->ms, (int)p->dets.size()));
        c->SetImages({ p->img });
        if (streamIsCam_) lastCamFrame_ = p->img;
        SetStatusText(wxString::Format("Inference: %.0f ms", p->ms), 3);
        SetStatusText(wxString::Format("FPS: %.1f", p->fps), 4);
        if ((listTick_++ % 6) == 0) UpdateDetList(p->dets);
        if (streamIsCam_ && !FindWindow(ID_CAM_CAPTURE)->IsEnabled()) UpdateButtons();
    }

    void HandleStreamEnd(uint64_t id, const wxString& msg) {
        if (id != streamId_) return;
        worker_.reset();
        streamPaused_ = false;
        SetStatusText(msg, 0);
        SetStatusText("FPS: -", 4);
        UpdateButtons();
    }

    // ---------------------------------------------------------------- FOLDER
    void OnDirOpen(wxCommandEvent&) {
        if (!RequireModel()) return;
        wxDirDialog dlg(this, "Select a folder containing images", lastDir_, wxDD_DEFAULT_STYLE | wxDD_DIR_MUST_EXIST);
        if (dlg.ShowModal() != wxID_OK) return;
        lastDir_ = dlg.GetPath();
        wxArrayString all;
        wxDir::GetAllFiles(dlg.GetPath(), &all, wxEmptyString, wxDIR_FILES);
        dirFiles_.clear();
        for (auto& f : all) {
            wxString e = wxFileName(f).GetExt().Lower();
            if (e == "jpg" || e == "jpeg" || e == "png" || e == "bmp" || e == "webp" || e == "tif" || e == "tiff")
                dirFiles_.push_back(f);
        }
        std::sort(dirFiles_.begin(), dirFiles_.end());
        if (dirFiles_.empty()) {
            wxMessageBox("No images were found in that folder.", "Folder", wxOK | wxICON_INFORMATION, this);
            UpdateButtons();
            return;
        }
        dirPath_ = dlg.GetPath();
        ShuffleFour();
    }

    void ShuffleFour() {
        if (!RequireModel() || dirFiles_.empty()) return;
        std::vector<wxString> pool = dirFiles_;
        std::shuffle(pool.begin(), pool.end(), rng_);
        dirSrc_.clear();
        dirNames_.clear();
        {
            wxBusyCursor bc;
            for (auto& f : pool) {
                if (dirSrc_.size() >= 4) break;
                cv::Mat m = ReadImageFile(f);
                if (m.empty()) continue;
                dirSrc_.push_back(m);
                dirNames_.push_back(wxFileName(f).GetFullName());
            }
        }
        dirInfo_->SetLabel(wxString::Format("%s   |   %d image(s) in folder", dirPath_, (int)dirFiles_.size()));
        dirReinfer_ = true;
        RunFolder();
    }

    void RunFolder() {
        if (dirSrc_.empty() || !engine_.Loaded()) return;
        wxBusyCursor bc;
        wxStopWatch sw;
        if (dirReinfer_ || dirLabels_.size() != dirSrc_.size()) {
            dirLabels_.clear();
            for (auto& m : dirSrc_) dirLabels_.push_back(engine_.Infer(m, settings_.Pre()));
            dirReinfer_ = false;
        }
        long ms = sw.Time();
        dirResults_.clear();
        DetSummary agg;
        std::vector<float> acc(256, 0.f);
        int valid = 0;
        for (size_t i = 0; i < dirSrc_.size(); ++i) {
            dirResults_.push_back(engine_.Render(dirSrc_[i], dirLabels_[i], settings_.alpha, settings_.palette));
            DetSummary s = Summarize(dirLabels_[i]);
            if (!s.empty()) ++valid;
            for (auto& kv : s) acc[kv.first] += kv.second;
        }
        for (int c = 0; c < 256; ++c)
            if (acc[c] > 0.f) agg.emplace_back(c, acc[c] / std::max(1, valid));
        std::sort(agg.begin(), agg.end(), [](auto& a, auto& b) { return a.second > b.second; });
        dirCanvas_->SetImages(dirResults_, 2, 2);
        dirCanvas_->SetCaptions(dirNames_);
        UpdateDetList(agg);
        SetStatusText(wxString::Format("%d image(s) parsed", (int)dirSrc_.size()), 0);
        SetStatusText(wxString::Format("Inference: %ld ms", ms), 3);
        dirStale_ = false;
        UpdateButtons();
    }

    void OnDirClear(wxCommandEvent&) {
        dirSrc_.clear();
        dirResults_.clear();
        dirLabels_.clear();
        dirNames_.clear();
        dirFiles_.clear();
        dirPath_.clear();
        dirCanvas_->Clear();
        dirInfo_->SetLabel("No folder selected");
        UpdateDetList({});
        SetStatusText("Cleared", 0);
        UpdateButtons();
    }

    void OnDirSave(wxCommandEvent&) {
        if (dirResults_.empty()) return;
        wxFileDialog dlg(this, "Save grid result", lastDir_, "folder_grid_parsed.png",
            "PNG (*.png)|*.png|JPEG (*.jpg)|*.jpg|BMP (*.bmp)|*.bmp", wxFD_SAVE | wxFD_OVERWRITE_PROMPT);
        if (dlg.ShowModal() != wxID_OK) return;
        SaveWithDialogExt(dlg, BuildGrid(dirResults_));
    }

    // 2x2 composite at full quality
    static cv::Mat BuildGrid(const std::vector<cv::Mat>& imgs) {
        int mw = 0, mh = 0;
        for (auto& m : imgs) { mw = std::max(mw, m.cols); mh = std::max(mh, m.rows); }
        const int cw = std::clamp(mw, 640, 1920), ch = std::clamp(mh, 480, 1440), gap = 12;
        cv::Mat canvas(ch * 2 + gap * 3, cw * 2 + gap * 3, CV_8UC3, cv::Scalar(70, 34, 56));
        for (size_t i = 0; i < imgs.size() && i < 4; ++i) {
            const cv::Mat& m = imgs[i];
            double s = std::min((double)cw / m.cols, (double)ch / m.rows);
            int tw = std::max(1, (int)std::lround(m.cols * s)), th = std::max(1, (int)std::lround(m.rows * s));
            cv::Mat r;
            cv::resize(m, r, cv::Size(tw, th), 0, 0, s < 1 ? cv::INTER_AREA : cv::INTER_CUBIC);
            int x = gap + (int)(i % 2) * (cw + gap) + (cw - tw) / 2;
            int y = gap + (int)(i / 2) * (ch + gap) + (ch - th) / 2;
            r.copyTo(canvas(cv::Rect(x, y, tw, th)));
        }
        return canvas;
    }

    // ---------------------------------------------------------------- close
    void OnClose(wxCloseEvent&) {
        StopStream();
        if (scanThread_.joinable()) scanThread_.join();
        Destroy();
    }

    // ---------------------------------------------------------------- members
    FaceParser engine_;
    Settings settings_;

    HeaderPanel* header_ = nullptr;
    wxNotebook* nb_ = nullptr;
    wxStaticText* modelLbl_ = nullptr, * detCount_ = nullptr, * lblAlpha_ = nullptr;
    wxSlider* slAlpha_ = nullptr;
    wxChoice* chMean_ = nullptr, * chOrder_ = nullptr;
    wxCheckBox* chkNorm_ = nullptr, * chkGpu_ = nullptr;
    wxListCtrl* detList_ = nullptr;
    wxString modelPath_;
    DetSummary lastSummary_;

    wxStaticText* imgInfo_ = nullptr, * vidInfo_ = nullptr, * camInfo_ = nullptr, * dirInfo_ = nullptr;
    ViewCanvas* imgCanvas_ = nullptr, * vidCanvas_ = nullptr, * camCanvas_ = nullptr, * dirCanvas_ = nullptr;
    wxButton* btnVidPlay_ = nullptr;

    wxTimer debounce_;
    std::mt19937 rng_;
    wxString lastDir_;

    // image
    cv::Mat imgSrc_, imgLabels_, imgResult_;
    wxString imgPath_;
    bool imgStale_ = false, imgReinfer_ = false;

    // video
    wxString videoPath_;

    // webcam
    std::vector<int> cameras_;
    int camPos_ = 0;
    bool scanning_ = false;
    std::thread scanThread_;
    cv::Mat lastCamFrame_;

    // folder
    std::vector<wxString> dirFiles_, dirNames_;
    wxString dirPath_;
    std::vector<cv::Mat> dirSrc_, dirLabels_, dirResults_;
    bool dirStale_ = false, dirReinfer_ = false;

    // streaming
    std::unique_ptr<StreamWorker> worker_;
    uint64_t streamId_ = 0;
    bool streamIsCam_ = false, streamPaused_ = false;
    int listTick_ = 0;
};

// ============================================================================
//  Application (splash + asynchronous default model load)
// ============================================================================
class App : public wxApp {
public:
    bool OnInit() override {
        if (!wxApp::OnInit()) return false;
        SetAppName("FaceParsingWx");
        SetVendorName("Makers");
        wxInitAllImageHandlers();
        try { cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR); }
        catch (...) {}

        splash_ = new SplashFrame();
        splash_->SetTarget(12, "Initializing wxWidgets...");
        splash_->Show();
        splash_->Update();
        wxYield();

        splash_->SetTarget(35, "Building interface...");
        frame_ = new MainFrame();
        SetTopWindow(frame_);

        wxFileName exe(wxStandardPaths::Get().GetExecutablePath());
        wxString cand[] = { wxFileName(exe.GetPath(), kDefaultModel).GetFullPath(),
                           wxFileName(wxGetCwd(), kDefaultModel).GetFullPath() };
        for (auto& c : cand)
            if (wxFileExists(c)) { modelPath_ = c; break; }

        sw_.Start();
        if (!modelPath_.empty()) {
            splash_->SetTarget(80, "Loading ONNX Runtime & model...");
            wxString p = modelPath_;
            bool gpu = frame_->UseGpu();
            loader_ = std::thread([this, p, gpu] {
                std::string err;
                loadOk_ = frame_->Engine().Load(p, err, gpu);
                loadErr_ = err;
                loadDone_ = true;
                });
        }
        else {
            loadOk_ = false;
            loadDone_ = true;
        }
        timer_.SetOwner(this);
        Bind(wxEVT_TIMER, &App::OnTick, this);
        timer_.Start(40);
        return true;
    }

    int OnExit() override {
        if (loader_.joinable()) loader_.join();
        return wxApp::OnExit();
    }

private:
    void OnTick(wxTimerEvent&) {
        if (!loadDone_) return;
        splash_->SetTarget(100, "Ready");
        if (splash_->Progress() < 99.5 || sw_.Time() < 1800) return;
        timer_.Stop();
        if (loader_.joinable()) loader_.join();
        frame_->OnStartupModel(loadOk_, loadErr_, modelPath_);
        splash_->Destroy();
        splash_ = nullptr;
        frame_->Maximize(true);   // open maximized
        frame_->Show(true);
        frame_->Raise();
    }

    SplashFrame* splash_ = nullptr;
    MainFrame* frame_ = nullptr;
    wxTimer timer_;
    wxStopWatch sw_;
    std::thread loader_;
    std::atomic<bool> loadDone_{ false };
    bool loadOk_ = false;
    std::string loadErr_;
    wxString modelPath_;
};

#ifdef _WIN32
// Own main() instead of WinMain so the Console subsystem links fine in Debug.
wxIMPLEMENT_APP_NO_MAIN(App);
int main() {
    return wxEntry(GetModuleHandle(nullptr), nullptr, nullptr, SW_SHOWNORMAL);
}
#else
wxIMPLEMENT_APP(App);
#endif