import QtQuick 2.6

Item {
    id: root
    property var animal
    property bool lightTheme: false
    property var stackTraits: {
        var result = []
        if (animal && animal.traits) {
            for (var i = 0; i < animal.traits.length; ++i)
                if (animal.traits[i].partnerId === undefined)
                    result.push(animal.traits[i])
        }
        return result
    }
    property real cardHeight: width * 923 / 612
    property real traitStep: cardHeight * 0.18
    property real stackTop: height - cardHeight - stackTraits.length * traitStep
    property int lightFood: animal && animal.lightFood ? animal.lightFood : 0
    function foodCapacity(trait) {
        var name = trait.propertyIndex === 1 ? trait.secondaryTrait : trait.trait
        return name === "Паразит" ? 2 : name === "Большой" || name === "Хищник" ? 1 : 0
    }
    function foodOffset(index) {
        var offset = 1
        for (var i = 0; i < index; ++i)
            offset += foodCapacity(stackTraits[i])
        return offset
    }
    property bool interactive: true
    property bool attackDragEnabled: false
    property bool attackerHighlighted: false
    property bool defenseTargetHighlighted: false
    property var highlightedTraitIds: []
    signal clicked()
    signal dragStarted(real x, real y)
    signal dragMoved(real x, real y)
    signal dragReleased(real x, real y)
    signal dragCancelled()
    opacity: 0
    scale: 0.88
    Component.onCompleted: appear.start()
    ParallelAnimation {
        id: appear
        NumberAnimation { target: root; property: "opacity"; to: 1; duration: 220 }
        NumberAnimation { target: root; property: "scale"; to: 1; duration: 280; easing.type: Easing.OutBack }
    }

    Repeater {
        model: root.stackTraits
        delegate: HandCard {
            lightTheme: root.lightTheme
            objectName: "playedTrait" + index
            property bool sleepingCard: root.animal && root.animal.sleeping === true &&
                                        modelData.trait === "Спячка" && modelData.propertyIndex === 0
            width: root.width
            height: root.cardHeight
            y: root.height - root.cardHeight - (index + 1) * root.traitStep
            z: -index - 1
            card: modelData
            rotation: sleepingCard ? 90 : modelData.propertyIndex === 1 ? 180 : 0
            selected: modelData.usable === true || root.highlightedTraitIds.indexOf(modelData.id) >= 0
            interactive: false
            property int foodOffset: root.foodOffset(index)
            property int foodCount: Math.min(root.foodCapacity(modelData),
                                             Math.max(0, (root.animal ? root.animal.food : 0) - foodOffset))
            property int lightFoodCount: Math.min(foodCount,
                                                  Math.max(0, root.lightFood - foodOffset))
            Row {
                objectName: "traitFood" + index
                x: 2
                y: modelData.propertyIndex === 1 ? parent.height - height - 2 : 2
                spacing: 2
                Repeater {
                    model: parent.parent.lightFoodCount
                    Rectangle {
                        width: Math.max(6, Math.min(14, root.traitStep - 4))
                        height: width
                        radius: width / 2
                        color: "#e4f6e8"
                        border.color: "#647d68"
                        border.width: 1
                    }
                }
                Repeater {
                    model: parent.parent.foodCount - parent.parent.lightFoodCount
                    Rectangle {
                        width: Math.max(6, Math.min(14, root.traitStep - 4))
                        height: width
                        radius: width / 2
                        color: "#354b3a"
                        border.color: "#d8eadb"
                        border.width: 1
                    }
                }
            }
            Rectangle {
                visible: modelData.fatStored === true
                width: Math.max(8, parent.width * 0.14)
                height: width
                radius: width / 2
                x: modelData.propertyIndex === 1 ? width * 0.2 : parent.width - width * 1.2
                y: modelData.propertyIndex === 1 ? parent.height - height * 1.2 : height * 0.2
                color: "#354b3a"
                border.color: "#d8eadb"
                border.width: 1
            }
        }
    }

    Rectangle {
        y: root.height - height
        width: root.width
        height: root.cardHeight
        radius: width * 0.05
        color: root.lightTheme ? "#e4ffe9" : "#001b0c"
        clip: true

        CreatureArt { anchors.fill: parent; lightTheme: root.lightTheme }
    }

    Rectangle {
        objectName: "attackHighlight"
        y: root.height - root.cardHeight
        width: root.width
        height: root.cardHeight
        z: 3
        visible: root.attackerHighlighted || root.defenseTargetHighlighted
        radius: width * 0.05
        color: "transparent"
        border.width: 3
        border.color: root.lightTheme ? "#246a34" : "#c5ffcf"
        Rectangle {
            anchors.fill: parent
            radius: parent.radius
            color: root.lightTheme ? "#00310a" : "#ffffff"
            opacity: 0.09
        }
    }

    Row {
        objectName: "animalFood"
        x: 2
        y: root.height - root.cardHeight + 2
        z: 2
        spacing: 2
        Repeater {
            model: root.animal && root.animal.food > 0 && root.animal.lightFood > 0 ? 1 : 0
            Rectangle {
                width: Math.max(8, Math.min(14, root.width * 0.13))
                height: width
                radius: width / 2
                color: "#e4f6e8"
                border.color: "#647d68"
            }
        }
        Repeater {
            model: root.animal && root.animal.food > 0 && !root.animal.lightFood ? 1 : 0
            Rectangle {
                width: Math.max(8, Math.min(14, root.width * 0.13))
                height: width
                radius: width / 2
                color: "#354b3a"
                border.color: "#d8eadb"
            }
        }
    }
    MouseArea {
        enabled: root.interactive
        y: root.stackTop
        width: root.width
        height: root.height - y
        preventStealing: root.attackDragEnabled
        property real startX: 0
        property real startY: 0
        property bool moved: false
        onPressed: {
            var p = mapToItem(null, mouse.x, mouse.y)
            startX = p.x
            startY = p.y
            moved = false
        }
        onPositionChanged: {
            if (!pressed || !root.attackDragEnabled)
                return
            var p = mapToItem(null, mouse.x, mouse.y)
            if (!moved && Math.abs(p.x - startX) + Math.abs(p.y - startY) > 8) {
                moved = true
                root.dragStarted(p.x, p.y)
            }
            if (moved)
                root.dragMoved(p.x, p.y)
        }
        onReleased: {
            if (moved) {
                var p = mapToItem(null, mouse.x, mouse.y)
                root.dragReleased(p.x, p.y)
            } else {
                root.clicked()
            }
        }
        onCanceled: if (moved) root.dragCancelled()
    }
}
