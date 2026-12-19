#include "InferenceWorker.h"

#include <algorithm>
#include <vector>

void InferenceWorker::loadModel(const DetectorConfig &cfg)
{
    QString error;
    const bool ok = m_detector.load(cfg, &error);
    emit modelLoaded(ok, m_detector.backendName(), error);
}

void InferenceWorker::process(const QImage &frame)
{
    double ms = 0.0;
    const QVector<Detection> dets = m_detector.detect(frame, &ms);
    emit resultReady(frame, dets, ms);
}

void InferenceWorker::benchmark(const QImage &frame, int iterations)
{
    if (!m_detector.isLoaded() || frame.isNull())
        return;
    for (int i = 0; i < 10; ++i) // warm-up
        m_detector.detect(frame);
    std::vector<double> times;
    times.reserve(iterations);
    for (int i = 0; i < iterations; ++i) {
        double ms = 0.0;
        m_detector.detect(frame, &ms);
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    double sum = 0.0;
    for (double t : times)
        sum += t;
    const double p95 = times[std::min<size_t>(times.size() - 1, static_cast<size_t>(times.size() * 0.95))];
    emit benchmarkFinished(iterations, sum / iterations, p95);
}
