// Console benchmark: measures end-to-end detector latency (preprocess + inference + NMS)
// over a folder of images on a chosen backend.
#include "Detector.h"

#include <QDir>
#include <QElapsedTimer>
#include <QGuiApplication>
#include <QTextStream>

#include <algorithm>
#include <vector>

int main(int argc, char *argv[])
{
    QGuiApplication app(argc, argv);
    QTextStream out(stdout);
    if (argc < 4) {
        out << "usage: uav_bench <model.onnx> <image_dir> <gpu|cpu> [repeats]\n";
        return 1;
    }
    DetectorConfig cfg;
    cfg.modelPath = QString::fromLocal8Bit(argv[1]);
    cfg.useGpu = QString(argv[3]) == "gpu";
    const int repeats = argc > 4 ? atoi(argv[4]) : 5;

    Detector det;
    QString err;
    if (!det.load(cfg, &err)) {
        out << "load failed: " << err << "\n";
        return 2;
    }
    QVector<QImage> images;
    for (const QFileInfo &fi : QDir(QString::fromLocal8Bit(argv[2])).entryInfoList({"*.jpg", "*.png", "*.jpeg"}, QDir::Files)) {
        QImage img(fi.absoluteFilePath());
        if (!img.isNull())
            images.push_back(img.convertToFormat(QImage::Format_RGB888));
    }
    if (images.isEmpty()) {
        out << "no images\n";
        return 3;
    }
    for (int i = 0; i < 10; ++i)
        det.detect(images[i % images.size()]);

    std::vector<double> e2e, infer;
    int detections = 0;
    for (int r = 0; r < repeats; ++r) {
        for (const QImage &img : images) {
            QElapsedTimer t;
            t.start();
            double ms = 0;
            detections += det.detect(img, &ms).size();
            e2e.push_back(t.nsecsElapsed() / 1e6);
            infer.push_back(ms);
        }
    }
    auto mean = [](const std::vector<double> &v) { double s = 0; for (double x : v) s += x; return s / v.size(); };
    std::sort(e2e.begin(), e2e.end());
    const double p95 = e2e[static_cast<size_t>(e2e.size() * 0.95)];
    const double med = e2e[e2e.size() / 2];
    std::vector<double> inf = infer;
    std::sort(inf.begin(), inf.end());
    const double infMed = inf[inf.size() / 2];
    out << "backend=" << det.backendName() << " images=" << images.size() << " runs=" << e2e.size() << "\n";
    out << QString("inference_ms mean=%1 median=%2 | end_to_end_ms mean=%3 median=%4 p95=%5 | fps(median)=%6 fps(mean)=%7 | detections=%8\n")
               .arg(mean(infer), 0, 'f', 2)
               .arg(infMed, 0, 'f', 2)
               .arg(mean(e2e), 0, 'f', 2)
               .arg(med, 0, 'f', 2)
               .arg(p95, 0, 'f', 2)
               .arg(1000.0 / med, 0, 'f', 1)
               .arg(1000.0 / mean(e2e), 0, 'f', 1)
               .arg(detections);
    return 0;
}
