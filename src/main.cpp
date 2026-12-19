#include "MainWindow.h"

#include <QApplication>
#include <QCommandLineParser>

int main(int argc, char *argv[])
{
    QApplication app(argc, argv);
    QApplication::setApplicationName("UAV Detection Qt");

    QCommandLineParser parser;
    parser.addHelpOption();
    QCommandLineOption source("source", "Image or video file to open at startup.", "file");
    QCommandLineOption shot("screenshot", "Save a window screenshot after the first detections, then exit.", "png");
    parser.addOption(source);
    parser.addOption(shot);
    parser.process(app);

    MainWindow w;
    w.show();
    if (parser.isSet(shot))
        w.setAutoScreenshot(parser.value(shot));
    if (parser.isSet(source))
        w.openPath(parser.value(source));
    return app.exec();
}
