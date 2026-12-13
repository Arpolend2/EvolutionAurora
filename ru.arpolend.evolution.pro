TARGET = ru.arpolend.evolution

CONFIG += \
    c++17 \
    link_pkgconfig \
    auroraapp

QT += core gui quick

AURORAAPP_ICONS = 86x86 108x108 128x128 172x172

HEADERS += \
    EvolutionGame.h \
    EvolutionBot.h \
    BotWeights.h \
    GraphPolicy.h \
    GraphBotWeights.h

SOURCES += \
    main.cpp \
    EvolutionGame.cpp \
    EvolutionBot.cpp

RESOURCES += \
    evolution.qrc

OTHER_FILES += \
    icons/86x86/ru.arpolend.evolution.png \
    icons/108x108/ru.arpolend.evolution.png \
    icons/128x128/ru.arpolend.evolution.png \
    icons/172x172/ru.arpolend.evolution.png \
    qml/evolution.qml \
    qml/CreatureArt.qml \
    qml/AnimalCard.qml \
    qml/HandCard.qml \
    qml/TraitAnimation.qml \
    qml/LightArtwork.qml \
    qml/English.js \
    qml/RulesPage.qml \
    rpm/ru.arpolend.evolution.spec \
    ru.arpolend.evolution.desktop \
    README.md
