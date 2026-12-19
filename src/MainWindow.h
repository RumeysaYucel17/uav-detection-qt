#pragma once

#include "Detector.h"

#include <QElapsedTimer>
#include <QMainWindow>
#include <QThread>

#include <atomic>

class QCamera;
class QComboBox;
class QLabel;
class QListWidget;
class QMediaCaptureSession;
class QMediaPlayer;
class QPushButton;
class QSlider;
class QVideoFrame;
class QVideoSink;
class InferenceWorker;

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow() override;

    // Open an image or video file directly (used by the --source command-line option).
    void openPath(const QString &path);
    // Save a screenshot of the window after the first results arrive, then quit (--screenshot).
    void setAutoScreenshot(const QString &path) { m_autoScreenshot = path; }

signals:
    void requestLoad(const DetectorConfig &cfg);
    void requestProcess(const QImage &frame);
    void requestBenchmark(const QImage &frame, int iterations);
    void requestThreshold(int classId, float value);

private slots:
    void openVideo();
    void openImage();
    void startCamera();
    void stopSource();
    void chooseModel();
    void reloadModel();
    void runBenchmark();
    void onVideoFrame(const QVideoFrame &frame);
    void onResult(const QImage &frame, const QVector<Detection> &dets, double inferenceMs);
    void onModelLoaded(bool ok, const QString &backend, const QString &error);
    void onBenchmarkFinished(int iterations, double meanMs, double p95Ms);

private:
    QWidget *buildControlPanel();
    QSlider *makeThresholdSlider(int classId, int initialPercent, QLabel *valueLabel);
    void submitFrame(const QImage &img);
    QImage drawDetections(const QImage &frame, const QVector<Detection> &dets) const;
    void updateStatus();

    // Media
    QMediaPlayer *m_player = nullptr;
    QVideoSink *m_sink = nullptr;
    QCamera *m_camera = nullptr;
    QMediaCaptureSession *m_capture = nullptr;

    // Inference
    QThread m_thread;
    InferenceWorker *m_worker = nullptr;
    std::atomic_bool m_busy{false};
    bool m_modelReady = false;
    QString m_modelPath;
    QImage m_lastFrame;
    QString m_pendingPath;
    QString m_autoScreenshot;
    int m_resultsSeen = 0;

    // UI
    QLabel *m_view = nullptr;
    QLabel *m_backendLabel = nullptr;
    QLabel *m_fpsLabel = nullptr;
    QLabel *m_latencyLabel = nullptr;
    QLabel *m_countLabel = nullptr;
    QLabel *m_benchLabel = nullptr;
    QLabel *m_modelLabel = nullptr;
    QComboBox *m_backendCombo = nullptr;
    QListWidget *m_log = nullptr;

    // Stats
    QElapsedTimer m_fpsTimer;
    int m_framesInWindow = 0;
    double m_fps = 0.0;
    double m_latencyEma = 0.0;
    qint64 m_dropped = 0;
    int m_fireCount = 0;
    int m_personCount = 0;
};
