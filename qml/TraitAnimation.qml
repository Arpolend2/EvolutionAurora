import QtQuick 2.6

Item {
    id: root
    property string name: ""
    property bool playing: true
    property bool lightTheme: false
    layer.enabled: lightTheme
    layer.effect: LightArtwork {}
    readonly property bool originalCardFrame: ((name === "swimming" || name === "cooperation"
            || name === "mimicry" || name === "scavenger" || name === "symbiosis"
            || name === "piracy" || name === "tail-loss" || name === "communication"
            || name === "grazing" || name === "hibernation" || name === "poisonous"
            || name === "camouflage" || name === "sharp-vision" || name === "predator")
            && sprite.currentFrame === 0)
        || (name === "large" && (sprite.currentFrame === 0 || sprite.currentFrame === sprite.frameCount - 1))

    function nameFor(trait) {
        var names = {
            "Водоплавающее": "swimming",
            "Большой": "large",
            "Сотрудничество": "cooperation",
            "Паразит": "parasite",
            "Быстрое": "running",
            "Мимикрия": "mimicry",
            "Падальщик": "scavenger",
            "Симбиоз": "symbiosis",
            "Пиратство": "piracy",
            "Отбрасывание хвоста": "tail-loss",
            "Взаимодействие": "communication",
            "Топотун": "grazing",
            "Спячка": "hibernation",
            "Ядовитое": "poisonous",
            "Норное": "burrowing",
            "Камуфляж": "camouflage",
            "Острое зрение": "sharp-vision"
        }
        return names[trait] || ""
    }

    AnimatedSprite {
        id: sprite
        objectName: "traitSprite"
        anchors.fill: parent
        source: root.playing && root.visible && root.name
                ? Qt.resolvedUrl("../assets/art/animated-" + root.name + ".png") : ""
        frameCount: root.name === "running" ? 96 : root.name === "piracy" ? 24 : 16
        frameWidth: root.name === "predator" ? 65 : root.name === "fat" ? 78 : 250
        frameHeight: root.name === "large" ? 145 : root.name === "predator" ? 74 :
                     root.name === "fat" ? 70 : 129
        frameDuration: root.name === "running" ? 90 : 280
        interpolate: false
        running: root.playing && root.visible && root.name.length > 0
    }
}
