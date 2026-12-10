#include <QGuiApplication>
#include <QQmlContext>
#include <QQuickView>
#include <QScopedPointer>
#include <QUrl>

#include <auroraapp.h>

#include "EvolutionGame.h"

int main(int argc, char* argv[])
{
    QScopedPointer<QGuiApplication> application(Aurora::Application::application(argc, argv));
    application->setOrganizationName(QStringLiteral("ru.arpolend"));
    application->setApplicationName(QStringLiteral("evolution"));
    application->setApplicationVersion(QStringLiteral("1.0.1"));

    QScopedPointer<QQuickView> view(Aurora::Application::createView());
    EvolutionGame game;
    view->rootContext()->setContextProperty(QStringLiteral("game"), &game);
    view->setSource(QUrl(QStringLiteral("qrc:/qml/evolution.qml")));
    view->show();

    return application->exec();
}
