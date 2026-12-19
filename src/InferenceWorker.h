#pragma once

#include "Detector.h"

#include <QObject>

// Runs the detector on a dedicated thread so the UI stays responsive.
class InferenceWorker : public QObject {
    Q_OBJECT
public:
    explicit InferenceWorker(QObject *parent = nullptr) : QObject(parent) {}

public slots:
    void loadModel(const DetectorConfig &cfg);
    void setThreshold(int classId, float value) { m_detector.setThreshold(classId, value); }
    void process(const QImage &frame);
    void benchmark(const QImage &frame, int iterations);

signals:
    void modelLoaded(bool ok, const QString &backend, const QString &error);
    void resultReady(const QImage &frame, const QVector<Detection> &detections, double inferenceMs);
    void benchmarkFinished(int iterations, double meanMs, double p95Ms);

private:
    Detector m_detector;
};
