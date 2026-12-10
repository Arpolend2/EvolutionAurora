import QtQuick 2.6

Image {
    property bool lightTheme: false
    layer.enabled: lightTheme
    layer.effect: LightArtwork {}
    source: Qt.resolvedUrl("../assets/art/animal.png")
    fillMode: Image.PreserveAspectFit
    smooth: true
}
