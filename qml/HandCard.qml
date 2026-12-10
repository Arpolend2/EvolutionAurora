import QtQuick 2.6
import "English.js" as English

Item {
    id: root
    property var card
    property bool selected: false
    property int selectedProperty: 0
    property bool animateIllustration: false
    property bool interactive: true
    property bool lightTheme: false
    property bool english: Qt.locale().name.toLowerCase().indexOf("en") === 0
    property bool symbiosisPointsRight: false
    signal pressedAt(real x, real y, int propertyIndex)
    signal movedAt(real x, real y)
    signal releasedAt(real x, real y)
    signal cancelled()

    layer.enabled: lightTheme
    layer.effect: LightArtwork {}

    function artworkPath(value) {
        if (!value)
            return ""
        var suffixes = { "": "single", "Хищник": "predator", "Жировой запас": "fat" }
        var name = illustration.nameFor(value.trait)
        var suffix = suffixes[value.secondaryTrait]
        if (!name || !suffix) {
            console.error("Неизвестное свойство карты:", value.trait, value.secondaryTrait)
            return ""
        }
        return Qt.resolvedUrl("../assets/cards/" + name + "-" + suffix + ".png")
    }

    Image {
        id: artwork
        objectName: "cardArtwork"
        anchors.fill: parent
        source: root.artworkPath(root.card)
        fillMode: Image.PreserveAspectFit
        smooth: true
        onStatusChanged: {
            if (status === Image.Error)
                console.error("Не удалось загрузить изображение карты:", source)
        }
    }
    Item {
        opacity: root.selectedProperty === 0 && illustration.originalCardFrame ? 0 : 1
        x: artwork.x + (artwork.width - artwork.paintedWidth) / 2
        y: artwork.y + (artwork.height - artwork.paintedHeight) / 2
        width: artwork.paintedWidth
        height: artwork.paintedHeight
        visible: !!root.card && illustration.name.length > 0 && root.animateIllustration
        clip: true
        property real artTop: illustration.name === "large" ? 160 : 200
        Rectangle {
            visible: root.selectedProperty === 0
            x: 0
            y: parent.height * parent.artTop / 923
            width: parent.width
            height: parent.height * (516 - parent.artTop) / 923
            color: "#012001"
        }
        TraitAnimation {
            id: illustration
            objectName: "cardTraitAnimation"
            visible: root.selectedProperty === 0
            playing: root.animateIllustration && root.selectedProperty === 0
            name: root.card ? nameFor(root.card.trait) : ""
            x: 0
            y: parent.height * parent.artTop / 923
            width: parent.width
            height: parent.height * (516 - parent.artTop) / 923
        }
        Rectangle {
            visible: root.selectedProperty === 1 && secondary.name.length > 0
            x: parent.width * (secondary.name === "predator" ? 10 : 450) / 612
            y: parent.height * (secondary.name === "predator" ? 768 : 776) / 923
            width: parent.width * (secondary.name === "predator" ? 130 : 156) / 612
            height: parent.height * (secondary.name === "predator" ? 148 : 140) / 923
            color: "#012001"
        }
        TraitAnimation {
            id: secondary
            objectName: "cardSecondaryAnimation"
            visible: root.selectedProperty === 1 && name.length > 0
            playing: root.animateIllustration && root.selectedProperty === 1
            name: !root.card ? "" : root.card.secondaryTrait === "Хищник" ? "predator" :
                  root.card.secondaryTrait === "Жировой запас" ? "fat" : ""
            x: parent.width * (name === "predator" ? 10 : 450) / 612
            y: parent.height * (name === "predator" ? 768 : 776) / 923
            width: parent.width * (name === "predator" ? 130 : 156) / 612
            height: parent.height * (name === "predator" ? 148 : 140) / 923
        }
    }
    Item {
        objectName: "englishCardText"
        visible: root.english && !!root.card && !!English.traits[root.card.trait]
        x: artwork.x + (artwork.width - artwork.paintedWidth) / 2
        y: artwork.y + (artwork.height - artwork.paintedHeight) / 2
        width: artwork.paintedWidth
        height: artwork.paintedHeight
        Rectangle {
            x: parent.width * 0.025
            y: parent.height * 0.025
            width: parent.width * 0.95
            height: parent.height * (root.card && root.card.trait === "Большой" ? 0.13 : 0.19)
            color: "#012001"
            Text {
                objectName: "englishCardTitle"
                anchors.fill: parent
                anchors.margins: parent.width * 0.025
                anchors.leftMargin: parent.width * (root.card && root.card.trait === "Симбиоз" ? 0.16 : 0.025)
                text: root.card && English.traits[root.card.trait] ? English.traits[root.card.trait][0] : ""
                color: "#d7ffe5"
                font.bold: true
                font.pixelSize: parent.width * 0.12
                fontSizeMode: Text.Fit
                minimumPixelSize: 1
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignTop
                wrapMode: Text.WordWrap
            }
        }
        Rectangle {
            x: parent.width * 0.035
            y: parent.height * 0.555
            width: parent.width * 0.93
            height: parent.height * 0.25
            color: "#012001"
            Text {
                objectName: "englishCardDescription"
                anchors.fill: parent
                anchors.margins: parent.width * 0.025
                text: root.card && English.traits[root.card.trait] ? English.traits[root.card.trait][1] : ""
                color: "#d7ffe5"
                font.pixelSize: parent.width * 0.054
                fontSizeMode: Text.Fit
                minimumPixelSize: 1
                wrapMode: Text.WordWrap
            }
        }
        Rectangle {
            visible: !!root.card && !!root.card.secondaryTrait && !!English.traits[root.card.secondaryTrait]
            x: root.card && root.card.secondaryTrait === "Хищник" ? parent.width * 0.23 : 0
            y: parent.height * 0.835
            width: parent.width * 0.73
            height: parent.height * 0.155
            color: "#012001"
            Text {
                objectName: "englishCardSecondary"
                anchors.fill: parent
                anchors.margins: parent.width * 0.025
                rotation: 180
                text: root.card && English.traits[root.card.secondaryTrait] ? English.traits[root.card.secondaryTrait][0] : ""
                color: "#d7ffe5"
                font.bold: true
                font.pixelSize: parent.width * 0.16
                fontSizeMode: Text.Fit
                minimumPixelSize: 1
                horizontalAlignment: Text.AlignHCenter
                verticalAlignment: Text.AlignVCenter
                wrapMode: Text.WordWrap
            }
        }
    }
    Item {
        id: symbiosisArrow
        objectName: "symbiosisArrow"
        visible: illustration.name === "symbiosis"
        x: artwork.x + (artwork.width - artwork.paintedWidth) / 2 + artwork.paintedWidth * 33 / 612
        y: artwork.y + (artwork.height - artwork.paintedHeight) / 2 + artwork.paintedHeight * 53 / 923
        width: artwork.paintedWidth * 63 / 612
        height: artwork.paintedHeight * 48 / 923
        rotation: root.symbiosisPointsRight ? 180 : 0
        readonly property real stroke: height * 0.23
        readonly property color ink: "#d7ffe5"

        Rectangle {
            anchors.verticalCenter: parent.verticalCenter
            width: parent.width
            height: parent.stroke
            radius: height / 2
            color: parent.ink
            antialiasing: true
        }
        Repeater {
            model: [-45, 45]
            Rectangle {
                anchors.verticalCenter: parent.verticalCenter
                width: parent.height * 0.63
                height: parent.stroke
                radius: height / 2
                color: parent.ink
                rotation: modelData
                transformOrigin: Item.Left
                antialiasing: true
            }
        }
    }
    Rectangle {
        anchors.fill: parent
        visible: root.selected
        radius: width * 0.052
        color: root.lightTheme ? "#00310a" : "#ffffff"
        opacity: 0.09
    }
    MouseArea {
        anchors.fill: parent
        enabled: root.interactive
        preventStealing: true
        onPressed: {
            var p = mapToItem(null, mouse.x, mouse.y)
            var prop = root.card && root.card.secondaryTrait.length > 0 && mouse.y > root.height * 0.82 ? 1 : 0
            root.pressedAt(p.x, p.y, prop)
        }
        onPositionChanged: {
            if (pressed) {
                var p = mapToItem(null, mouse.x, mouse.y)
                root.movedAt(p.x, p.y)
            }
        }
        onReleased: {
            var p = mapToItem(null, mouse.x, mouse.y)
            root.releasedAt(p.x, p.y)
        }
        onCanceled: root.cancelled()
    }
}
