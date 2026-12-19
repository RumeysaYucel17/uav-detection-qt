#pragma once

#include <QImage>
#include <QRectF>
#include <QString>
#include <QVector>

#include <memory>
#include <string>
#include <vector>

namespace Ort {
class Env;
class Session;
}

struct Detection {
    int classId = 0;
    float score = 0.f;
    QRectF box; // in original image coordinates
};

struct DetectorConfig {
    QString modelPath;
    bool useGpu = true;            // DirectML (any DX12 GPU) when true, CPU otherwise
    float classThresholds[2] = {0.20f, 0.35f}; // fire, person (class-based dynamic thresholds)
    float nmsIou = 0.45f;
};

// YOLOv8 ONNX detector running on ONNX Runtime (DirectML or CPU execution provider).
class Detector {
public:
    Detector();
    ~Detector();

    bool load(const DetectorConfig &cfg, QString *error);
    bool isLoaded() const { return m_session != nullptr; }
    QString backendName() const { return m_backend; }

    void setThreshold(int classId, float value);
    QVector<Detection> detect(const QImage &frame, double *inferenceMs = nullptr);

    static QStringList classNames() { return {"fire", "person"}; }

private:
    void letterbox(const QImage &src, float *dst, float &scale, int &padX, int &padY) const;
    static float iou(const QRectF &a, const QRectF &b);

    std::unique_ptr<Ort::Env> m_env;
    std::unique_ptr<Ort::Session> m_session;
    DetectorConfig m_cfg;
    QString m_backend;
    int m_inputW = 640;
    int m_inputH = 640;
    std::string m_inputName;
    std::string m_outputName;
    std::vector<float> m_inputTensor;
};
