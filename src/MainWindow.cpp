#include "MainWindow.h"
#include "InferenceWorker.h"

#include <QApplication>
#include <QCamera>
#include <QComboBox>
#include <QDateTime>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QLabel>
#include <QListWidget>
#include <QMediaCaptureSession>
#include <QMediaDevices>
#include <QMediaPlayer>
#include <QMessageBox>
#include <QPainter>
#include <QPushButton>
#include <QSlider>
#include <QStatusBar>
#include <QTimer>
#include <QVBoxLayout>
#include <QVideoFrame>
#include <QVideoSink>

namespace {
const QColor kClassColors[2] = {QColor(255, 80, 0), QColor(0, 200, 255)}; // fire, person
}

MainWindow::MainWindow(QWidget *parent) : QMainWindow(parent)
{
    setWindowTitle("UAV Fire & Person Detection – Qt / ONNX Runtime");
    resize(1280, 760);

    m_view = new QLabel(tr("Open a video, an image or a camera to start"));
    m_view->setAlignment(Qt::AlignCenter);
    m_view->setMinimumSize(640, 480);
    m_view->setStyleSheet("background:#111; color:#aaa; font-size:15px;");
    m_view->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);

    auto *central = new QWidget;
    auto *layout = new QHBoxLayout(central);
    layout->addWidget(m_view, 1);
    layout->addWidget(buildControlPanel());
    setCentralWidget(central);

    // Media pipeline
    m_sink = new QVideoSink(this);
    m_player = new QMediaPlayer(this);
    m_player->setVideoSink(m_sink);
    connect(m_sink, &QVideoSink::videoFrameChanged, this, &MainWindow::onVideoFrame);

    // Inference thread
    qRegisterMetaType<DetectorConfig>("DetectorConfig");
    qRegisterMetaType<QVector<Detection>>("QVector<Detection>");
    m_worker = new InferenceWorker;
    m_worker->moveToThread(&m_thread);
    connect(&m_thread, &QThread::finished, m_worker, &QObject::deleteLater);
    connect(this, &MainWindow::requestLoad, m_worker, &InferenceWorker::loadModel);
    connect(this, &MainWindow::requestProcess, m_worker, &InferenceWorker::process);
    connect(this, &MainWindow::requestBenchmark, m_worker, &InferenceWorker::benchmark);
    connect(this, &MainWindow::requestThreshold, m_worker, &InferenceWorker::setThreshold);
    connect(m_worker, &InferenceWorker::resultReady, this, &MainWindow::onResult);
    connect(m_worker, &InferenceWorker::modelLoaded, this, &MainWindow::onModelLoaded);
    connect(m_worker, &InferenceWorker::benchmarkFinished, this, &MainWindow::onBenchmarkFinished);
    m_thread.start();

    m_modelPath = QApplication::applicationDirPath() + "/models/best.onnx";
    m_fpsTimer.start();
    reloadModel();
}

MainWindow::~MainWindow()
{
    m_player->stop();
    if (m_camera)
        m_camera->stop();
    m_thread.quit();
    m_thread.wait();
}

QSlider *MainWindow::makeThresholdSlider(int classId, int initialPercent, QLabel *valueLabel)
{
    auto *slider = new QSlider(Qt::Horizontal);
    slider->setRange(5, 95);
    slider->setValue(initialPercent);
    valueLabel->setText(QString("%1%").arg(initialPercent));
    connect(slider, &QSlider::valueChanged, this, [this, classId, valueLabel](int v) {
        valueLabel->setText(QString("%1%").arg(v));
        emit requestThreshold(classId, v / 100.f);
    });
    return slider;
}

QWidget *MainWindow::buildControlPanel()
{
    auto *panel = new QWidget;
    panel->setFixedWidth(330);
    auto *v = new QVBoxLayout(panel);

    // Source
    auto *srcBox = new QGroupBox(tr("Source"));
    auto *srcLayout = new QVBoxLayout(srcBox);
    auto *btnVideo = new QPushButton(tr("Open video…"));
    auto *btnImage = new QPushButton(tr("Open image…"));
    auto *btnCamera = new QPushButton(tr("Start camera"));
    auto *btnStop = new QPushButton(tr("Stop"));
    for (auto *b : {btnVideo, btnImage, btnCamera, btnStop})
        srcLayout->addWidget(b);
    connect(btnVideo, &QPushButton::clicked, this, &MainWindow::openVideo);
    connect(btnImage, &QPushButton::clicked, this, &MainWindow::openImage);
    connect(btnCamera, &QPushButton::clicked, this, &MainWindow::startCamera);
    connect(btnStop, &QPushButton::clicked, this, &MainWindow::stopSource);
    v->addWidget(srcBox);

    // Model
    auto *modelBox = new QGroupBox(tr("Model"));
    auto *modelLayout = new QFormLayout(modelBox);
    m_modelLabel = new QLabel;
    m_modelLabel->setWordWrap(true);
    auto *btnModel = new QPushButton(tr("Choose ONNX model…"));
    m_backendCombo = new QComboBox;
    m_backendCombo->addItems({tr("GPU (DirectML)"), tr("CPU")});
    connect(btnModel, &QPushButton::clicked, this, &MainWindow::chooseModel);
    connect(m_backendCombo, &QComboBox::currentIndexChanged, this, &MainWindow::reloadModel);
    modelLayout->addRow(tr("File:"), m_modelLabel);
    modelLayout->addRow(btnModel);
    modelLayout->addRow(tr("Backend:"), m_backendCombo);
    v->addWidget(modelBox);

    // Thresholds (class-based dynamic thresholds)
    auto *thrBox = new QGroupBox(tr("Confidence thresholds"));
    auto *thrLayout = new QFormLayout(thrBox);
    auto *fireVal = new QLabel;
    auto *personVal = new QLabel;
    auto *fireRow = new QHBoxLayout;
    fireRow->addWidget(makeThresholdSlider(0, 20, fireVal));
    fireRow->addWidget(fireVal);
    auto *personRow = new QHBoxLayout;
    personRow->addWidget(makeThresholdSlider(1, 35, personVal));
    personRow->addWidget(personVal);
    thrLayout->addRow(tr("Fire:"), fireRow);
    thrLayout->addRow(tr("Person:"), personRow);
    v->addWidget(thrBox);

    // Telemetry
    auto *statBox = new QGroupBox(tr("Performance"));
    auto *statLayout = new QFormLayout(statBox);
    m_backendLabel = new QLabel("-");
    m_fpsLabel = new QLabel("-");
    m_latencyLabel = new QLabel("-");
    m_countLabel = new QLabel("-");
    m_benchLabel = new QLabel("-");
    m_benchLabel->setWordWrap(true);
    auto *btnBench = new QPushButton(tr("Benchmark (200 runs)"));
    connect(btnBench, &QPushButton::clicked, this, &MainWindow::runBenchmark);
    statLayout->addRow(tr("Backend:"), m_backendLabel);
    statLayout->addRow(tr("Pipeline FPS:"), m_fpsLabel);
    statLayout->addRow(tr("Inference:"), m_latencyLabel);
    statLayout->addRow(tr("Detections:"), m_countLabel);
    statLayout->addRow(btnBench);
    statLayout->addRow(tr("Result:"), m_benchLabel);
    v->addWidget(statBox);

    // Alert log
    auto *logBox = new QGroupBox(tr("Alert log"));
    auto *logLayout = new QVBoxLayout(logBox);
    m_log = new QListWidget;
    logLayout->addWidget(m_log);
    v->addWidget(logBox, 1);
    return panel;
}

void MainWindow::chooseModel()
{
    const QString path = QFileDialog::getOpenFileName(this, tr("ONNX model"), QFileInfo(m_modelPath).absolutePath(),
                                                      tr("ONNX models (*.onnx)"));
    if (path.isEmpty())
        return;
    m_modelPath = path;
    reloadModel();
}

void MainWindow::reloadModel()
{
    m_modelReady = false;
    m_modelLabel->setText(QFileInfo(m_modelPath).fileName());
    m_backendLabel->setText(tr("loading…"));
    DetectorConfig cfg;
    cfg.modelPath = m_modelPath;
    cfg.useGpu = m_backendCombo->currentIndex() == 0;
    emit requestLoad(cfg);
}

void MainWindow::onModelLoaded(bool ok, const QString &backend, const QString &error)
{
    m_modelReady = ok;
    m_backendLabel->setText(ok ? backend : tr("not loaded"));
    if (!ok)
        statusBar()->showMessage(tr("Model could not be loaded: %1").arg(error));
    else
        statusBar()->showMessage(tr("Model loaded on %1").arg(backend), 4000);
    if (ok && !m_pendingPath.isEmpty()) {
        const QString p = m_pendingPath;
        m_pendingPath.clear();
        openPath(p);
    }
}

void MainWindow::openPath(const QString &path)
{
    if (!m_modelReady) { // open once the model has finished loading
        m_pendingPath = path;
        return;
    }
    stopSource();
    const QString ext = QFileInfo(path).suffix().toLower();
    if (QStringList{"jpg", "jpeg", "png", "bmp"}.contains(ext)) {
        QImage img(path);
        if (img.isNull())
            return;
        m_lastFrame = img;
        submitFrame(img);
    } else {
        m_player->setSource(QUrl::fromLocalFile(path));
        m_player->play();
    }
}

void MainWindow::openVideo()
{
    const QString path = QFileDialog::getOpenFileName(this, tr("Video"), QString(),
                                                      tr("Videos (*.mp4 *.avi *.mkv *.mov)"));
    if (path.isEmpty())
        return;
    stopSource();
    m_player->setSource(QUrl::fromLocalFile(path));
    m_player->play();
}

void MainWindow::openImage()
{
    const QString path = QFileDialog::getOpenFileName(this, tr("Image"), QString(),
                                                      tr("Images (*.jpg *.jpeg *.png *.bmp)"));
    if (path.isEmpty())
        return;
    stopSource();
    QImage img(path);
    if (img.isNull())
        return;
    m_lastFrame = img;
    submitFrame(img);
}

void MainWindow::startCamera()
{
    const auto cams = QMediaDevices::videoInputs();
    if (cams.isEmpty()) {
        QMessageBox::warning(this, tr("Camera"), tr("No camera found."));
        return;
    }
    stopSource();
    if (!m_capture) {
        m_capture = new QMediaCaptureSession(this);
        m_capture->setVideoSink(m_sink);
    }
    delete m_camera;
    m_camera = new QCamera(cams.first(), this);
    m_capture->setCamera(m_camera);
    m_camera->start();
}

void MainWindow::stopSource()
{
    m_player->stop();
    if (m_camera)
        m_camera->stop();
}

void MainWindow::onVideoFrame(const QVideoFrame &frame)
{
    if (!frame.isValid())
        return;
    if (m_busy.load()) {
        ++m_dropped; // keep latency low: never queue frames behind a running inference
        return;
    }
    QImage img = frame.toImage();
    if (img.isNull())
        return;
    m_lastFrame = img;
    submitFrame(img);
}

void MainWindow::submitFrame(const QImage &img)
{
    if (!m_modelReady) {
        m_view->setPixmap(QPixmap::fromImage(img).scaled(m_view->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
        return;
    }
    m_busy = true;
    emit requestProcess(img.convertToFormat(QImage::Format_RGB888));
}

QImage MainWindow::drawDetections(const QImage &frame, const QVector<Detection> &dets) const
{
    QImage out = frame.convertToFormat(QImage::Format_RGB32);
    QPainter p(&out);
    p.setRenderHint(QPainter::Antialiasing);
    const int pen = std::max(2, out.width() / 400);
    QFont f = p.font();
    f.setPixelSize(std::max(14, out.width() / 60));
    f.setBold(true);
    p.setFont(f);
    const QStringList names = Detector::classNames();
    for (const Detection &d : dets) {
        const QColor c = kClassColors[d.classId % 2];
        p.setPen(QPen(c, pen));
        p.setBrush(Qt::NoBrush);
        p.drawRect(d.box);
        const QString label = QString("%1 %2%").arg(names.value(d.classId)).arg(qRound(d.score * 100));
        const QRectF textRect = p.fontMetrics().boundingRect(label).adjusted(-4, -2, 4, 2);
        const QRectF bg(d.box.left(), std::max(0.0, d.box.top() - textRect.height()), textRect.width(), textRect.height());
        p.fillRect(bg, c);
        p.setPen(Qt::black);
        p.drawText(bg, Qt::AlignCenter, label);
    }
    return out;
}

void MainWindow::onResult(const QImage &frame, const QVector<Detection> &dets, double inferenceMs)
{
    m_busy = false;

    m_fireCount = m_personCount = 0;
    for (const Detection &d : dets)
        (d.classId == 0 ? m_fireCount : m_personCount)++;

    m_latencyEma = m_latencyEma == 0.0 ? inferenceMs : 0.9 * m_latencyEma + 0.1 * inferenceMs;
    ++m_framesInWindow;
    if (m_fpsTimer.elapsed() >= 1000) {
        m_fps = m_framesInWindow * 1000.0 / m_fpsTimer.elapsed();
        m_framesInWindow = 0;
        m_fpsTimer.restart();
    }

    if (m_fireCount > 0 || m_personCount > 0) {
        const QString time = QDateTime::currentDateTime().toString("HH:mm:ss");
        const QString msg = QString("%1  fire: %2  person: %3").arg(time).arg(m_fireCount).arg(m_personCount);
        if (m_log->count() == 0 || m_log->item(0)->text().mid(10) != msg.mid(10)) {
            m_log->insertItem(0, msg);
            if (m_fireCount > 0)
                m_log->item(0)->setForeground(kClassColors[0]);
            while (m_log->count() > 300)
                delete m_log->takeItem(m_log->count() - 1);
        }
    }

    m_view->setPixmap(QPixmap::fromImage(drawDetections(frame, dets))
                          .scaled(m_view->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
    updateStatus();

    if (!m_autoScreenshot.isEmpty() && ++m_resultsSeen == 1) {
        QTimer::singleShot(2500, this, [this] {
            grab().save(m_autoScreenshot);
            QApplication::quit();
        });
    }
}

void MainWindow::updateStatus()
{
    m_fpsLabel->setText(QString::number(m_fps, 'f', 1));
    m_latencyLabel->setText(QString("%1 ms").arg(m_latencyEma, 0, 'f', 1));
    m_countLabel->setText(QString("fire %1 | person %2 | dropped %3").arg(m_fireCount).arg(m_personCount).arg(m_dropped));
}

void MainWindow::runBenchmark()
{
    if (!m_modelReady || m_lastFrame.isNull()) {
        QMessageBox::information(this, tr("Benchmark"), tr("Load a model and open an image or video first."));
        return;
    }
    m_benchLabel->setText(tr("running…"));
    emit requestBenchmark(m_lastFrame.convertToFormat(QImage::Format_RGB888), 200);
}

void MainWindow::onBenchmarkFinished(int iterations, double meanMs, double p95Ms)
{
    m_benchLabel->setText(QString("%1 runs: mean %2 ms (%3 FPS), p95 %4 ms")
                              .arg(iterations)
                              .arg(meanMs, 0, 'f', 2)
                              .arg(1000.0 / meanMs, 0, 'f', 1)
                              .arg(p95Ms, 0, 'f', 2));
}
