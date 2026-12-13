import QtQuick 2.6
import Sailfish.Silica 1.0
import "English.js" as English

Page {
    id: rulesPage
    objectName: "rulesPage"
    allowedOrientations: Orientation.All
    readonly property bool landscape: width > height
    property bool english: Qt.locale().name.toLowerCase().indexOf("en") === 0
    readonly property real artWidth: Math.min(content.width * (landscape ? 0.22 : 0.3), Theme.dp(190))

    property var entries: [
        { header: "Цель игры", text: "Каждый игрок выводит своих животных и развивает их свойства. "
              + "Игра длится несколько ходов, пока не закончится колода. Побеждает тот, "
              + "чьи выжившие животные и их свойства принесут больше очков.", image: "animal" },
        { header: "Подготовка", text: "Каждый игрок получает 6 карт. Первый игрок выбирается случайно "
              + "и меняется каждый ход по часовой стрелке. Ход состоит из четырёх фаз: развитие, "
              + "определение кормовой базы, питание, вымирание и получение карт." },
        { header: "1. Развитие", text: "Игроки по очереди разыгрывают по одной карте. Карту можно выложить "
              + "рубашкой вверх как новое животное или положить под своё животное как свойство. "
              + "У карт с двумя свойствами выбирается одно — нижнее (Хищник или Жировой запас) "
              + "или основное. Одно животное не может иметь два одинаковых свойства, кроме Жирового запаса. "
              + "Парные свойства кладутся сразу на двух своих животных, а Паразит — на животное соперника. "
              + "Спасовавший игрок больше не выкладывает карты до конца фазы.", trait: "Водоплавающее" },
        { header: "2. Кормовая база", text: "Бросаются кубики, и в центр стола выкладываются светлые фишки еды: "
              + "для 2 игроков — 1 кубик + 2, для 3 — 2 кубика, для 4 — 2 кубика + 2.", anim: "grazing" },
        { header: "3. Питание", text: "Игроки по очереди берут по одной фишке из кормовой базы и кладут её "
              + "на ненакормленное животное. Животному нужна 1 фишка, а свойства Большой, Хищник и Паразит "
              + "увеличивают потребность. Животное накормлено, когда фишек на нём столько, сколько ему нужно. "
              + "В свою очередь игрок-человек может применять свойства вручную только до взятия фишки из кормовой базы. "
              + "Автоматические свойства срабатывают как обычно. Игрок, который не может или не хочет "
              + "кормиться, пасует. Фаза заканчивается, когда все спасовали или никто не может действовать.",
          anim: "communication" },
        { header: "Хищники", text: "Вместо взятия еды Хищник может напасть на любое животное — своё или чужое, "
              + "если его свойства это позволяют. Каждый Хищник нападает не больше одного раза за ход. "
              + "При нападении нажмите на защищающееся животное и выберите подсвеченное свойство. "
              + "После завершения нападения ход атакующего автоматически заканчивается. "
              + "Съеденное животное погибает, а Хищник получает 2 тёмные фишки. Тёмные фишки — еда "
              + "из свойств, они не уменьшают кормовую базу.", trait: "Большой", secondary: "Хищник" },
        { header: "4. Вымирание и новые карты", text: "Ненакормленные животные погибают вместе со своими "
              + "свойствами и уходят в сброс владельца. Фишки еды снимаются, фишки жира остаются. "
              + "Затем каждый получает карты по одной по кругу: число выживших животных + 1, "
              + "а если у игрока нет ни животных, ни карт — 6.", anim: "poisonous" },
        { header: "Конец игры и очки", text: "Если к началу хода колода пуста, этот ход последний. "
              + "После вымирания подсчитываются очки: 2 за каждое выжившее животное, 1 за каждое свойство "
              + "(парное свойство считается один раз), ещё +1 за Хищника и Большого и +2 за Паразита. "
              + "При равенстве очков побеждает игрок с большим сбросом.", anim: "hibernation" },
        { header: "Свойства" },
        { title: "Хищник", trait: "Большой", secondary: "Хищник",
          text: "Требует +1 еды. Может нападать на других животных. Несовместим с Падальщиком." },
        { title: "Жировой запас", trait: "Большой", secondary: "Жировой запас",
          text: "Еда сверх потребности сохраняется фишкой жира на свободном запасе. "
              + "В свою очередь жир можно превратить в тёмные фишки. Животное может иметь несколько запасов." },
        { title: "Водоплавающее", trait: "Водоплавающее",
          text: "Атаковать его может только водоплавающий Хищник, а такой Хищник не может нападать "
              + "на животных без Водоплавающего." },
        { title: "Большой", trait: "Большой", variant: "Хищник",
          text: "Требует +1 еды. Атаковать его может только Большой Хищник." },
        { title: "Быстрое", trait: "Быстрое",
          text: "При нападении бросьте кубик: на 4, 5 или 6 животное убегает, "
              + "а Хищник больше не нападает в этот ход." },
        { title: "Мимикрия", trait: "Мимикрия",
          text: "При нападении можно перенаправить Хищника на другое своё животное, "
              + "которое он может съесть." },
        { title: "Отбрасывание хвоста", trait: "Отбрасывание хвоста",
          text: "При нападении сбросьте это или другое свойство животного: оно выживает, "
              + "а Хищник получает 1 тёмную фишку." },
        { title: "Ядовитое", trait: "Ядовитое", variant: "Хищник",
          text: "Хищник, съевший это животное, погибает в фазу вымирания этого хода." },
        { title: "Норное", trait: "Норное", variant: "Хищник",
          text: "Накормленное животное нельзя атаковать." },
        { title: "Камуфляж", trait: "Камуфляж", variant: "Хищник",
          text: "Атаковать его может только Хищник с Острым зрением." },
        { title: "Острое зрение", trait: "Острое зрение", variant: "Хищник",
          text: "Хищник с этим свойством может нападать на животных с Камуфляжем." },
        { title: "Падальщик", trait: "Падальщик",
          text: "Когда съедено другое животное, получает 1 тёмную фишку. Если падальщиков несколько, "
              + "еду получает первый по кругу, начиная с владельца Хищника. Несовместим с Хищником." },
        { title: "Пиратство", trait: "Пиратство",
          text: "Один раз в ход заберите фишку еды у животного, которое уже получило еду, "
              + "но ещё не накормлено." },
        { title: "Топотун", trait: "Топотун", variant: "Хищник",
          text: "В свою очередь питания можно уничтожить 1 фишку кормовой базы." },
        { title: "Спячка", trait: "Спячка", variant: "Хищник",
          text: "В свою очередь питания животное становится накормленным. Нельзя применять "
              + "два хода подряд и в последний ход." },
        { title: "Паразит", trait: "Паразит", variant: "Хищник",
          text: "Кладётся на животное соперника. Требует +2 еды." },
        { title: "Сотрудничество (парное)", trait: "Сотрудничество", variant: "Хищник",
          text: "Когда одно животное пары получает еду, второе сразу получает тёмную фишку." },
        { title: "Взаимодействие (парное)", trait: "Взаимодействие", variant: "Хищник",
          text: "Когда одно животное пары получает светлую фишку, второе сразу берёт ещё одну "
              + "светлую фишку из кормовой базы." },
        { title: "Симбиоз (парное)", trait: "Симбиоз",
          text: "Нажмите на карту в руке, чтобы развернуть стрелку, затем положите карту между соседними животными. "
              + "Стрелка указывает на симбионта. Пока он жив, второе животное нельзя атаковать, "
              + "а кормить его можно только после того, как накормлен симбионт." }
    ]

    function animSize(name) {
        return name === "predator" ? 74 / 65 : name === "fat" ? 70 / 78 : name === "large" ? 145 / 250 : 129 / 250
    }

    SilicaFlickable {
        id: flick
        anchors.fill: parent
        contentHeight: content.height + Theme.paddingLarge
        Column {
            id: content
            width: Math.min(parent.width, Theme.dp(1000))
            anchors.horizontalCenter: parent.horizontalCenter
            spacing: Theme.paddingMedium
            PageHeader { title: rulesPage.english ? "Rules" : "Правила" }
            Repeater {
                model: rulesPage.entries
                Column {
                    id: entry
                    objectName: "rulesEntry" + index
                    width: content.width
                    spacing: Theme.paddingSmall
                    readonly property bool onScreen: y + height > flick.contentY
                                                     && y < flick.contentY + flick.height
                    readonly property bool active: onScreen && rulesPage.status === PageStatus.Active
                    readonly property bool hasArt: !!(modelData.trait || modelData.anim || modelData.image)
                    SectionHeader {
                        objectName: "rulesHeader" + index
                        visible: !!modelData.header
                        text: rulesPage.english ? (English.rules[index].header || "") : (modelData.header || "")
                    }
                    Item {
                        x: Theme.horizontalPageMargin
                        width: parent.width - 2 * x
                        visible: !!modelData.text
                        height: Math.max(art.height, textColumn.height)
                        Item {
                            id: art
                            readonly property real cardHeight: width * 923 / 612
                            readonly property real propertyDivider: width * 755 / 612
                            visible: entry.hasArt
                            width: entry.hasArt ? rulesPage.artWidth : 0
                            height: !entry.hasArt ? 0 : modelData.trait ? cardExample.height :
                                    modelData.image ? width * 297 / 216 : width * rulesPage.animSize(modelData.anim)
                            Item {
                                id: cardExample
                                objectName: "rulesCardExample"
                                visible: !!modelData.trait
                                width: parent.width
                                height: modelData.secondary ? art.cardHeight - art.propertyDivider :
                                        modelData.variant ? art.propertyDivider : art.cardHeight
                                clip: !!(modelData.secondary || modelData.variant)
                                rotation: modelData.secondary ? 180 : 0
                                HandCard {
                                    lightTheme: Theme.colorScheme !== Theme.LightOnDark
                                    y: modelData.secondary ? -art.propertyDivider : 0
                                    width: parent.width
                                    height: art.cardHeight
                                    interactive: false
                                    card: modelData.trait ? { trait: modelData.trait, secondaryTrait: modelData.secondary || modelData.variant || "" } : null
                                    selectedProperty: modelData.secondary ? 1 : 0
                                    animateIllustration: entry.active
                                }
                            }
                            TraitAnimation {
                                lightTheme: Theme.colorScheme !== Theme.LightOnDark
                                anchors.fill: parent
                                visible: !!modelData.anim
                                name: modelData.anim || ""
                                playing: entry.active
                            }
                            CreatureArt {
                                anchors.fill: parent
                                visible: !!modelData.image
                                lightTheme: Theme.colorScheme !== Theme.LightOnDark
                            }
                        }
                        Column {
                            id: textColumn
                            x: art.width + (entry.hasArt ? Theme.paddingLarge : 0)
                            width: parent.width - x
                            spacing: Theme.paddingSmall
                            Label {
                                objectName: "rulesTitle" + index
                                width: parent.width
                                visible: !!modelData.title
                                text: rulesPage.english ? (English.rules[index].title || "") : (modelData.title || "")
                                color: palette.highlightColor
                                font.pixelSize: Theme.fontSizeMedium
                                wrapMode: Text.Wrap
                            }
                            Label {
                                objectName: "rulesText" + index
                                width: parent.width
                                text: rulesPage.english ? (English.rules[index].text || "") : (modelData.text || "")
                                font.pixelSize: Theme.fontSizeSmall
                                wrapMode: Text.Wrap
                            }
                        }
                    }
                }
            }
        }
        VerticalScrollDecorator {}
    }
}
