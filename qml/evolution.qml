import QtQuick 2.6
import Sailfish.Silica 1.0
import "English.js" as English

ApplicationWindow {
    id: app
    allowedOrientations: Orientation.All
    _defaultPageOrientations: Orientation.All
    readonly property bool lightTheme: Theme.colorScheme !== Theme.LightOnDark
    property bool english: Qt.locale().name.toLowerCase().indexOf("en") === 0
    function tr(ru, en) { return english ? en : ru }
    function message(value) { return english ? English.message(value) : value }
    function playerName(value) { return english ? English.player(value) : value }
    function traitName(value) { return english ? English.trait(value) : value }
    // The game uses its own green accent instead of the system ambience colour.
    palette.highlightColor: lightTheme ? "#175a2a" : "#8fdc9c"
    palette.secondaryHighlightColor: lightTheme ? "#337a43" : "#62a872"
    palette.highlightBackgroundColor: lightTheme ? "#9bddaa" : "#3f9d55"
    palette.highlightDimmerColor: lightTheme ? "#d9f4de" : "#0b2e16"
    property int setupPlayers: 2
    property int setupBots: 0
    property int selectedCardIndex: -1
    property int selectedProperty: 0
    property var botActionQueue: []
    property var botActionCurrent: null
    signal cancelBotAnimations()

    function enqueueBotAction(action) {
        botActionQueue = botActionQueue.concat([action])
        botPlaybackSchedule.restart()
    }

    function startBotPlayback() {
        var current = pageStack.currentPage
        if (botActionCurrent || botActionQueue.length === 0 || !current ||
                current.defenseDiceActive ||
                current.objectName !== "gamePage")
            return
        botActionCurrent = botActionQueue[0]
        botActionQueue = botActionQueue.slice(1)
        current.startBotAnimation()
    }

    function finishBotPlayback() {
        botActionCurrent = null
        startBotPlayback()
    }

    Connections {
        target: game
        onBotAction: app.enqueueBotAction(action)
    }
    Connections {
        target: pageStack
        onCurrentPageChanged: botPlaybackSchedule.restart()
    }
    Timer {
        id: botPlaybackSchedule
        interval: 1
        onTriggered: app.startBotPlayback()
    }

    cover: Component {
        CoverBackground {
            id: gameCover
            property var player: game.started && game.activePlayer >= 0 &&
                                 game.activePlayer < game.players.length
                                 ? game.players[game.activePlayer] : null
            Column {
                anchors.fill: parent
                anchors.margins: Theme.paddingSmall
                spacing: Theme.paddingSmall
                Text {
                    objectName: "coverTitle"
                    visible: !gameCover.player
                    width: parent.width
                    text: app.tr("Эволюция", "Evolution")
                    color: Theme.primaryColor
                    font.bold: true
                    font.pixelSize: Theme.fontSizeExtraSmall
                    elide: Text.ElideRight
                }
                Flickable {
                    width: parent.width
                    height: Math.max(0, gameCover.height - y - Theme.paddingSmall)
                    contentHeight: coverAnimals.height
                    clip: true
                    Column {
                        id: coverAnimals
                        width: parent.width
                        spacing: Theme.paddingSmall
                        Text {
                            visible: !gameCover.player || gameCover.player.animals.length === 0
                            width: parent.width
                            text: gameCover.player ? app.tr("Нет животных", "No animals") : app.tr("Нет активной партии", "No active game")
                            color: Theme.primaryColor
                            font.pixelSize: Theme.fontSizeExtraSmall
                            wrapMode: Text.Wrap
                        }
                        Repeater {
                            model: gameCover.player ? gameCover.player.animals : []
                            delegate: Row {
                                width: coverAnimals.width
                                spacing: Theme.paddingSmall
                                CreatureArt {
                                    lightTheme: app.lightTheme
                                    width: Math.min(coverAnimals.width * 0.22, Theme.dp(42))
                                    height: width * 1.5
                                }
                                Text {
                                    objectName: "coverAnimal" + modelData.id
                                    width: parent.width - x
                                    property var traits: modelData.traits
                                    text: {
                                        var names = []
                                        for (var i = 0; i < traits.length; ++i)
                                            names.push(app.traitName(traits[i].propertyIndex === 1
                                                       ? traits[i].secondaryTrait : traits[i].trait))
                                        return names.join(", ")
                                    }
                                    color: Theme.primaryColor
                                    font.pixelSize: Math.max(9, Theme.fontSizeExtraSmall * 0.8)
                                    wrapMode: Text.Wrap
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    initialPage: setupPage

    Component {
        id: setupPage
        Page {
            id: setup
            objectName: "setupPage"
            property real gap: Math.max(4, Math.min(Theme.paddingSmall, width * 0.012))
            forwardNavigation: game.started
            Timer {
                interval: 1
                running: true
                onTriggered: {
                    if (game.started && pageStack.currentPage === setup && !pageStack.nextPage(setup))
                        pageStack.pushAttached(mainPage)
                }
            }
            Item {
                id: menuArtwork
                objectName: "menuArtwork"
                anchors.fill: parent
                clip: true
                property var images: [
                    "swimming", "cooperation", "running", "symbiosis",
                    "communication", "hibernation", "camouflage", "sharp-vision"
                ]
                Repeater {
                    model: menuArtwork.images
                    TraitAnimation {
                        lightTheme: app.lightTheme
                        objectName: "menuArtwork" + index
                        property real progress: 0
                        name: modelData
                        width: Math.min(menuArtwork.width, menuArtwork.height) * 0.38
                        height: width * 316 / 612
                        x: menuArtwork.width * ((index * 0.37 + 0.08) % 1)
                           - width / 2
                        y: menuArtwork.height * ((index * 0.618 + 0.14) % 1) - height / 2
                        rotation: index * 137.5
                        opacity: 0.11 * (1 - Math.cos((progress + index / menuArtwork.images.length) * 2 * Math.PI))
                        playing: setup.visible && pageStack.currentPage === setup
                        NumberAnimation on progress {
                            from: 0
                            to: 1
                            duration: 14000 + index * 1500
                            loops: Animation.Infinite
                            running: setup.visible && pageStack.currentPage === setup
                        }
                    }
                }
            }
            SilicaFlickable {
                anchors.fill: parent
                contentHeight: setupColumn.height + setup.gap * 2
                clip: true
                Column {
                    id: setupColumn
                    width: Math.min(parent.width, Theme.dp(620))
                    anchors.horizontalCenter: parent.horizontalCenter
                    spacing: setup.gap
                    PageHeader { objectName: "setupTitle"; title: app.tr("Эволюция", "Evolution") }
                    Label {
                        x: Theme.horizontalPageMargin
                        width: parent.width - 2 * x
                        text: app.tr("Локальная партия: передавайте устройство между игроками или добавьте ботов.", "Play locally: pass the device between players or add bots.")
                        wrapMode: Text.Wrap
                        color: Theme.secondaryColor
                    }
                    Label {
                        width: parent.width
                        visible: game.persistenceError.length > 0
                        text: app.message(game.persistenceError)
                        color: app.lightTheme ? "#9b271c" : "#ff9d8b"
                        wrapMode: Text.Wrap
                    }
                    ComboBox {
                        objectName: "setupPlayerCount"
                        width: parent.width
                        label: app.tr("Игроков", "Players")
                        currentIndex: app.setupPlayers - 2
                        onCurrentIndexChanged: {
                            app.setupPlayers = currentIndex + 2
                            if (app.setupBots >= app.setupPlayers)
                                app.setupBots = app.setupPlayers - 1
                        }
                        menu: ContextMenu {
                            MenuItem { text: app.tr("2 игрока", "2 players") }
                            MenuItem { text: app.tr("3 игрока", "3 players") }
                            MenuItem { text: app.tr("4 игрока", "4 players") }
                        }
                    }
                    ComboBox {
                        width: parent.width
                        label: app.tr("Ботов", "Bots")
                        currentIndex: app.setupBots
                        onCurrentIndexChanged: app.setupBots = currentIndex
                        menu: ContextMenu {
                            MenuItem { text: app.tr("Без ботов", "No bots") }
                            MenuItem { text: app.tr("1 бот", "1 bot") }
                            MenuItem { text: app.tr("2 бота", "2 bots"); enabled: app.setupPlayers > 2 }
                            MenuItem { text: app.tr("3 бота", "3 bots"); enabled: app.setupPlayers > 3 }
                        }
                    }
                    Button {
                        objectName: "resumeGame"
                        anchors.horizontalCenter: parent.horizontalCenter
                        visible: game.started
                        text: app.tr("Продолжить игру", "Continue game")
                        onClicked: {
                            if (!pageStack.nextPage(setup))
                                pageStack.pushAttached(mainPage)
                            pageStack.navigateForward()
                        }
                    }
                    Button {
                        objectName: "startGame"
                        anchors.horizontalCenter: parent.horizontalCenter
                        text: game.started ? app.tr("Новая игра", "New game") : app.tr("Начать игру", "Start game")
                        onClicked: {
                            app.cancelBotAnimations()
                            app.botActionQueue = []
                            app.botActionCurrent = null
                            if (game.startGame(app.setupPlayers, app.setupBots)) {
                                pageStack.pushAttached(mainPage)
                                pageStack.navigateForward()
                            }
                        }
                    }
                    Button {
                        objectName: "rulesButton"
                        anchors.horizontalCenter: parent.horizontalCenter
                        text: app.tr("Правила", "Rules")
                        onClicked: pageStack.push(Qt.resolvedUrl("RulesPage.qml"))
                    }
                }
                VerticalScrollDecorator {}
            }
        }
    }

    Component {
        id: mainPage
        Page {
            id: page
            objectName: "gamePage"
            property var playerData: defenseDice.active ? defenseDice.beforePlayers :
                                     app.botActionCurrent ? app.botActionCurrent.beforePlayers : game.players
            readonly property bool defenseDiceActive: defenseDice.active
            property int lastHumanPerspective: -1
            readonly property int humanPerspectiveCandidate: {
                if (defenseActive && isHumanPlayer(game.defense.ownerIndex))
                    return game.defense.ownerIndex
                if (!defenseDice.active && !app.botActionCurrent && app.botActionQueue.length === 0 &&
                        isHumanPlayer(game.activePlayer))
                    return game.activePlayer
                return -1
            }
            onHumanPerspectiveCandidateChanged: {
                if (humanPerspectiveCandidate >= 0)
                    lastHumanPerspective = humanPerspectiveCandidate
            }
            readonly property int displayedActivePlayer: {
                if (defenseDice.active)
                    return defenseDice.beforeViewedPlayer
                if (humanPerspectiveCandidate >= 0)
                    return humanPerspectiveCandidate
                if (isHumanPlayer(lastHumanPerspective))
                    return lastHumanPerspective
                for (var i = 0; i < playerData.length; ++i)
                    if (!playerData[i].bot)
                        return playerData[i].index
                return game.activePlayer
            }
            property real gap: Math.max(4, Math.min(Theme.paddingSmall, width * 0.012))
            property real unit: Math.max(11, Math.min(Theme.fontSizeExtraSmall, width * 0.024))
            property bool landscape: width > height
            property real boardSize: Math.max(0, landscape
                                               ? Math.min((height - 2 * gap) * 0.95, width * 0.62)
                                               : Math.min(width - 2 * gap, height * 0.62))
            property bool draggingCard: false
            property bool gestureMoved: false
            property int dragIndex: -1
            property int dragProperty: 0
            property var dragCard: null
            property var rightFacingSymbiosisCards: []
            property real dragX: 0
            property real dragY: 0
            property real pressX: 0
            property real pressY: 0
            property real handScrollStart: 0
            property string dropNotice: ""
            property bool draggingFood: false
            property real foodX: 0
            property real foodY: 0
            property var inspectedAnimal: null
            property var attackAnimal: null
            property real attackX: 0
            property real attackY: 0
            property int selectedAttacker: -1
            property int selectedPirate: -1
            property var piracyTarget: null
            property var fatAnimal: null
            property bool defenseConfirmed: false
            property string defenseChoice: ""
            readonly property bool defensePending: game.defense && game.defense.target !== undefined
            readonly property bool defenseActive: defensePending && !defenseDice.active && !app.botActionCurrent &&
                                                  app.botActionQueue.length === 0
            property bool singleHuman: {
                var humans = 0
                for (var i = 0; i < playerData.length; ++i)
                    if (!playerData[i].bot) ++humans
                return humans === 1
            }
            readonly property bool defenseReady: singleHuman || defenseConfirmed
            onDefenseActiveChanged: {
                if (defenseActive) {
                    if (!defenseDice.finishing)
                        defenseConfirmed = false
                    defenseChoice = ""
                    inspectedAnimal = null
                    selectedAttacker = -1
                    selectedPirate = -1
                    piracyTarget = null
                    fatAnimal = null
                }
            }
            Component.onCompleted: botPlaybackSchedule.restart()
            Connections {
                target: app
                onCancelBotAnimations: {
                    botAnimationStart.stop()
                    botMotion.stop()
                }
            }
            function startBotAnimation() {
                botAnimationStart.restart()
            }
            function isHumanPlayer(index) {
                for (var i = 0; i < playerData.length; ++i)
                    if (playerData[i].index === index)
                        return !playerData[i].bot
                return false
            }
            function seatForPlayer(index) {
                for (var i = 0; i < seatsRepeater.count; ++i) {
                    var seat = seatsRepeater.itemAt(i)
                    if (seat && seat.player.index === index)
                        return seat
                }
                return null
            }
            function pointForAnimal(id) {
                for (var i = 0; i < seatsRepeater.count; ++i) {
                    var seat = seatsRepeater.itemAt(i)
                    var item = seat.animalItem(id)
                    if (item) {
                        var card = item.card
                        return card.mapToItem(page, card.width / 2, card.height - card.cardHeight / 2)
                    }
                }
                return null
            }
            function pointsRightOnCard(rotation, target, partner) {
                var angle = rotation * Math.PI / 180
                return (target.x - partner.x) * Math.cos(angle) +
                       (target.y - partner.y) * Math.sin(angle) > 0
            }
            function pointForNewAnimal(seat) {
                var view = seat.cardsView
                var count = seat.cardsRepeater.count
                if (count > 0) {
                    var last = seat.cardsRepeater.itemAt(count - 1).card
                    var p = last.mapToItem(view, last.width / 2, last.height - last.cardHeight / 2)
                    if (seat.horizontalSeat)
                        p.x += view.cardWidth + 3
                    else
                        p.y += view.cardWidth + 3
                    return view.mapToItem(page, Math.max(0, Math.min(view.width, p.x)),
                                          Math.max(0, Math.min(view.height, p.y)))
                }
                var x = seat.horizontalSeat ? view.hibernationOverhang + view.cardWidth / 2 :
                        seat.relativeSeat === 1 ? view.width - view.cardHeight / 2 : view.cardHeight / 2
                var y = seat.horizontalSeat ? (seat.relativeSeat === 2 ? view.height - view.cardHeight / 2 :
                                               view.cardHeight / 2) :
                        view.hibernationOverhang + view.cardWidth / 2
                return view.mapToItem(page, x, y)
            }
            function animalHitAt(x, y) {
                var inViewport = boardViewport.mapFromItem(page, x, y)
                if (inViewport.x < 0 || inViewport.y < 0 ||
                        inViewport.x > boardViewport.width || inViewport.y > boardViewport.height)
                    return null
                for (var s = seatsRepeater.count - 1; s >= 0; --s) {
                    var zone = seatsRepeater.itemAt(s)
                    var inView = zone.cardsView.mapFromItem(page, x, y)
                    if (inView.x < 0 || inView.y < 0 ||
                            inView.x > zone.cardsView.width || inView.y > zone.cardsView.height)
                        continue
                    for (var a = 0; a < zone.cardsRepeater.count; ++a) {
                        var animalItem = zone.cardsRepeater.itemAt(a).card
                        var local = animalItem.mapFromItem(page, x, y)
                        if (local.x >= 0 && local.y >= animalItem.stackTop &&
                                local.x <= animalItem.width && local.y <= animalItem.height)
                            return { card: animalItem, view: zone.cardsView,
                                     owner: zone.player.index }
                    }
                }
                return null
            }

            function animalAt(x, y) {
                var hit = animalHitAt(x, y)
                return hit ? hit.card.animal.id : -1
            }

            function pairAt(x, y, symbiosisRight) {
                for (var s = seatsRepeater.count - 1; s >= 0; --s) {
                    var zone = seatsRepeater.itemAt(s)
                    var inView = zone.cardsView.mapFromItem(page, x, y)
                    if (inView.x < 0 || inView.y < 0 ||
                            inView.x > zone.cardsView.width || inView.y > zone.cardsView.height)
                        continue
                    for (var i = 0; i + 1 < zone.cardsRepeater.count; ++i) {
                        var first = zone.cardsRepeater.itemAt(i).card
                        var second = zone.cardsRepeater.itemAt(i + 1).card
                        var a = first.mapToItem(page, first.width / 2, first.height - first.cardHeight / 2)
                        var b = second.mapToItem(page, second.width / 2, second.height - second.cardHeight / 2)
                        var aTop = first.mapToItem(page, 0, first.stackTop)
                        var aBottom = first.mapToItem(page, first.width, first.height)
                        var bTop = second.mapToItem(page, 0, second.stackTop)
                        var bBottom = second.mapToItem(page, second.width, second.height)
                        var cross = zone.horizontalSeat ? y : x
                        var crossStart = zone.horizontalSeat
                                         ? Math.min(aTop.y, aBottom.y, bTop.y, bBottom.y)
                                         : Math.min(aTop.x, aBottom.x, bTop.x, bBottom.x)
                        var crossEnd = zone.horizontalSeat
                                       ? Math.max(aTop.y, aBottom.y, bTop.y, bBottom.y)
                                       : Math.max(aTop.x, aBottom.x, bTop.x, bBottom.x)
                        if (cross < crossStart || cross > crossEnd)
                            continue
                        var position = zone.horizontalSeat ? x : y
                        var firstPosition = zone.horizontalSeat ? a.x : a.y
                        var secondPosition = zone.horizontalSeat ? b.x : b.y
                        if (position < Math.min(firstPosition, secondPosition) ||
                                position > Math.max(firstPosition, secondPosition))
                            continue
                        var firstChosen = symbiosisRight === undefined
                                        ? Math.abs(position - firstPosition) <= Math.abs(position - secondPosition)
                                        : (firstPosition > secondPosition) === symbiosisRight
                        return firstChosen
                               ? { first: first.animal.id, second: second.animal.id }
                               : { first: second.animal.id, second: first.animal.id }
                    }
                }
                return null
            }

            function moveFood(x, y) {
                var p = page.mapFromItem(null, x, y)
                foodX = p.x
                foodY = p.y
            }

            function endFood(x, y) {
                moveFood(x, y)
                var target = animalAt(foodX, foodY)
                draggingFood = false
                if (game.phase === "feeding" && !defensePending && target >= 0) {
                    var before = game.foodSupply
                    game.feedAnimal(target)
                    if (game.foodSupply === before && game.phase === "feeding") {
                        dropNotice = game.status
                        dropFeedback.restart()
                    }
                }
            }

            function moveAttack(x, y) {
                var p = page.mapFromItem(null, x, y)
                attackX = p.x
                attackY = p.y
            }

            function performAttack(attackerId, targetId) {
                selectedAttacker = -1
                defenseConfirmed = false
                if (targetId < 0) {
                    dropNotice = "Выберите другое животное"
                    dropFeedback.restart()
                } else if (!game.attackAnimal(attackerId, targetId)) {
                    dropNotice = game.status
                    dropFeedback.restart()
                }
            }

            function inspectOrAttack(animal) {
                if (defensePending) {
                    if (!defenseActive || !defenseReady)
                        return
                    if (defenseChoice === "mimic") {
                        if (isMimicTarget(animal.id)) {
                            defenseChoice = ""
                            resolveChosenDefense("mimic", animal.id)
                        }
                    } else if (animal.id === game.defense.target) {
                        inspectedAnimal = animal
                    }
                } else if (selectedPirate >= 0) {
                    piracyTarget = animal
                } else if (selectedAttacker >= 0)
                    performAttack(selectedAttacker, animal.id)
                else
                    inspectedAnimal = animal
            }

            function isMimicTarget(id) {
                var alternatives = game.defense.alternatives || []
                for (var i = 0; i < alternatives.length; ++i)
                    if (alternatives[i].id === id)
                        return true
                return false
            }

            function defenseTraitUsable(animal, trait) {
                if (!defenseActive || !defenseReady || !animal || animal.id !== game.defense.target)
                    return false
                if (defenseChoice === "tail") {
                    var cards = game.defense.cards || []
                    for (var i = 0; i < cards.length; ++i)
                        if (cards[i].id === trait.id)
                            return true
                    return false
                }
                var name = trait.propertyIndex === 1 ? trait.secondaryTrait : trait.trait
                if (game.defense.fast)
                    return name === "Быстрое"
                return (name === "Мимикрия" && (game.defense.alternatives || []).length > 0) ||
                       (name === "Отбрасывание хвоста" && (game.defense.cards || []).length > 0)
            }

            function traitUsable(animal, trait) {
                return defensePending ? defenseTraitUsable(animal, trait) : trait.usable === true
            }

            function defenseTraitIds(animal) {
                var ids = []
                if (animal && animal.traits)
                    for (var i = 0; i < animal.traits.length; ++i)
                        if (defenseTraitUsable(animal, animal.traits[i]))
                            ids.push(animal.traits[i].id)
                return ids
            }

            function resolveChosenDefense(action, choice) {
                if (!game.resolveDefense(action, choice)) {
                    dropNotice = game.status
                    dropFeedback.restart()
                }
            }

            function activateAnimalTrait(animal, trait) {
                var name = trait.propertyIndex === 1 ? trait.secondaryTrait : trait.trait
                if (defensePending) {
                    if (!defenseTraitUsable(animal, trait))
                        return
                    if (defenseChoice === "tail") {
                        defenseChoice = ""
                        inspectedAnimal = null
                        resolveChosenDefense("tail", trait.id)
                    } else if (name === "Быстрое") {
                        inspectedAnimal = null
                        defenseDice.startRoll()
                    } else if (name === "Мимикрия") {
                        defenseChoice = "mimic"
                        inspectedAnimal = null
                    } else if (name === "Отбрасывание хвоста") {
                        defenseChoice = "tail"
                    }
                    return
                }
                if (name === "Пиратство") {
                    selectedPirate = animal.id
                    inspectedAnimal = null
                    dropNotice = "Выберите животное с едой"
                    dropFeedback.restart()
                } else if (name === "Хищник") {
                    selectedAttacker = animal.id
                    inspectedAnimal = null
                    dropNotice = "Выберите другое животное"
                    dropFeedback.restart()
                } else if (name === "Жировой запас") {
                    fatAnimal = animal
                    inspectedAnimal = null
                } else if (game.activateTrait(animal.id, trait.id)) {
                    inspectedAnimal = null
                } else {
                    inspectedAnimal = null
                    dropNotice = game.status
                    dropFeedback.restart()
                }
            }

            function stealSelectedFood(light) {
                var success = game.stealFood(selectedPirate, piracyTarget.id, light)
                piracyTarget = null
                selectedPirate = -1
                if (!success) {
                    dropNotice = game.status
                    dropFeedback.restart()
                }
            }

            function symbiosisPointsRight(cardId) {
                return rightFacingSymbiosisCards.indexOf(cardId) >= 0
            }

            function flipSymbiosisArrow(cardId) {
                var cards = rightFacingSymbiosisCards.slice()
                var index = cards.indexOf(cardId)
                if (index >= 0)
                    cards.splice(index, 1)
                else
                    cards.push(cardId)
                rightFacingSymbiosisCards = cards
            }

            function beginCardGesture(index, propertyIndex, x, y) {
                var p = page.mapFromItem(null, x, y)
                dragIndex = index
                dragProperty = propertyIndex
                dragCard = game.hand[index]
                pressX = p.x
                pressY = p.y
                dragX = p.x
                dragY = p.y
                handScrollStart = handView.contentY
                gestureMoved = false
                draggingCard = false
                app.selectedCardIndex = index
                app.selectedProperty = propertyIndex
            }

            function moveCardGesture(x, y) {
                if (!dragCard)
                    return
                var p = page.mapFromItem(null, x, y)
                var dx = p.x - pressX
                var dy = p.y - pressY
                if (Math.abs(dx) + Math.abs(dy) > 8)
                    gestureMoved = true
                var handTopLeft = handView.mapToItem(page, 0, 0)
                var towardBoard = landscape ? p.x < handTopLeft.x : p.y < handTopLeft.y
                if (gestureMoved && (draggingCard || towardBoard)) {
                    draggingCard = true
                    dragX = p.x
                    dragY = p.y
                } else if (gestureMoved) {
                    handView.contentY = Math.max(0, Math.min(handView.contentHeight - handView.height,
                                                            handScrollStart - dy))
                }
            }

            function endCardGesture(x, y) {
                var p = page.mapFromItem(null, x, y)
                if (draggingCard && dragCard && game.phase === "development") {
                    var inViewport = boardViewport.mapFromItem(page, p.x, p.y)
                    if (inViewport.x >= 0 && inViewport.y >= 0 &&
                            inViewport.x <= boardViewport.width && inViewport.y <= boardViewport.height) {
                        var targetId = animalAt(p.x, p.y)
                        var playedId = dragCard.id
                        var traitName = dragProperty === 1 ? dragCard.secondaryTrait : dragCard.trait
                        var isPair = traitName === "Сотрудничество" || traitName === "Взаимодействие" ||
                                     traitName === "Симбиоз"
                        var symbiosisRight = traitName === "Симбиоз" ? symbiosisPointsRight(playedId) : undefined
                        var pair = isPair ? pairAt(p.x, p.y, symbiosisRight) : null
                        var invalidPairDrop = isPair && !pair && targetId >= 0
                        if (pair)
                            game.playPairTrait(dragIndex, pair.first, pair.second, dragProperty)
                        else if (invalidPairDrop) {
                            dropNotice = "Положите карту между соседними животными"
                            dropFeedback.restart()
                        } else if (targetId >= 0)
                            game.playTrait(dragIndex, targetId, dragProperty)
                        else
                            game.playAnimal(dragIndex)
                        var stillInHand = false
                        for (var i = 0; i < game.hand.length; ++i)
                            if (game.hand[i].id === playedId)
                                stillInHand = true
                        if (!stillInHand) {
                            app.selectedCardIndex = -1
                            dropNotice = pair || targetId >= 0 ? "Свойство добавлено" : "Новое животное"
                            dropFeedback.restart()
                        } else if (!invalidPairDrop) {
                            dropNotice = game.status
                            dropFeedback.restart()
                        }
                    }
                } else if (!gestureMoved && dragCard && dragCard.trait === "Симбиоз" &&
                           game.phase === "development") {
                    flipSymbiosisArrow(dragCard.id)
                }
                draggingCard = false
                dragCard = null
                dragIndex = -1
            }

            Item {
                anchors.fill: parent
                visible: game.started

                Flickable {
                    id: boardViewport
                    objectName: "boardViewport"
                    x: page.landscape ? page.gap : (parent.width - width) / 2
                    y: page.landscape ? (parent.height - height) / 2 : page.gap
                    width: page.boardSize
                    height: width
                    contentWidth: width
                    contentHeight: height
                    interactive: false
                    clip: true
                    flickableDirection: Flickable.HorizontalAndVerticalFlick

                Rectangle {
                    id: table
                    objectName: "gameTable"
                    width: boardViewport.contentWidth
                    height: width
                    color: Theme.colorScheme === Theme.LightOnDark ? "black" : "white"
                    clip: true

                    Image {
                        objectName: "tableTexture"
                        anchors.fill: parent
                        visible: Theme.colorScheme === Theme.LightOnDark
                        source: Qt.resolvedUrl("../assets/art/black-wood.png")
                        fillMode: Image.PreserveAspectCrop
                    }

                    Item {
                        id: deck
                        objectName: "deck"
                        anchors.centerIn: parent
                        width: {
                            for (var i = 0; i < seatsRepeater.count; ++i) {
                                var seat = seatsRepeater.itemAt(i)
                                if (seat && seat.player.index === game.activePlayer)
                                    return seat.cardsView.cardWidth
                            }
                            return table.width * 0.13
                        }
                        height: width * 923 / 612 + thickness
                        property real thickness: table.width * 0.025 *
                                                 Math.max(0, Math.min(1, game.cardsRemaining /
                                                                        (game.playerCount === 2 ? 42 : 84)))
                        Repeater {
                            model: game.cardsRemaining > 0 ? 8 : 0
                            delegate: Rectangle {
                                width: deck.width
                                height: width * 923 / 612
                                y: deck.thickness * (7 - index) / 7
                                radius: width * 0.06
                                color: app.lightTheme ? "#d4ecd9" : "#143d22"
                                border.color: app.lightTheme ? "#41794e" : "#8bbc95"
                                border.width: 1
                            }
                        }
                        Rectangle {
                            objectName: "deckTop"
                            visible: game.cardsRemaining > 0
                            width: deck.width
                            height: width * 923 / 612
                            radius: width * 0.06
                            color: app.lightTheme ? "#e4ffe9" : "#001b0c"
                            border.color: app.lightTheme ? "#41794e" : "#8bbc95"
                            border.width: 1
                            clip: true
                            CreatureArt { anchors.fill: parent; lightTheme: app.lightTheme }
                        }
                    }

                    Repeater {
                        id: seatsRepeater
                        model: page.playerData
                        delegate: Item {
                            id: zone
                            property var player: modelData
                            property alias cardsView: animalsView
                            property alias cardsRepeater: animalRepeater
                            function animalItem(id) {
                                for (var i = 0; i < animalRepeater.count; ++i) {
                                    var item = animalRepeater.itemAt(i)
                                    if (item && item.animal.id === id)
                                        return item
                                }
                                return null
                            }
                            function animalCenter(item) {
                                if (!item)
                                    return Qt.point(0, 0)
                                var card = item.card
                                var offset = (card.height - card.cardHeight) / 2
                                return Qt.point(animalGrid.x + item.x + card.x + card.width / 2 +
                                                (cardRotation === -90 ? offset : cardRotation === 90 ? -offset : 0),
                                                animalGrid.y + item.y + card.y + card.height / 2 +
                                                (cardRotation === 0 ? offset : cardRotation === 180 ? -offset : 0))
                            }
                            property int relativeSeat: {
                                var count = game.playerCount
                                var relative = (player.index - page.displayedActivePlayer + count) % count
                                if (count === 2)
                                    return relative === 0 ? 2 : 0
                                if (count === 3)
                                    return relative === 0 ? 2 : relative === 1 ? 3 : 1
                                return relative === 0 ? 2 : relative === 1 ? 3 : relative === 2 ? 0 : 1
                            }
                            property bool horizontalSeat: relativeSeat === 0 || relativeSeat === 2
                            property int cardRotation: relativeSeat === 0 ? 180 :
                                                       relativeSeat === 1 ? -90 :
                                                       relativeSeat === 3 ? 90 : 0
                            property real inset: table.width * 0.025
                            property real depth: Math.min(table.width - 2 * inset,
                                                          Math.max(table.width * 0.205,
                                                                   animalsView.cardHeight *
                                                                   (1 + animalsView.maxTraits * 0.18) +
                                                                   animalsView.pairExtension + 6))
                            x: horizontalSeat ? table.width * 0.22 :
                               relativeSeat === 1 ? table.width - width - inset : inset
                            y: relativeSeat === 0 ? inset :
                               relativeSeat === 2 ? table.height - height - inset : table.height * 0.23
                            width: horizontalSeat ? table.width * 0.56 : depth
                            height: horizontalSeat ? depth : table.height * 0.54
                            Flickable {
                                id: animalsView
                                objectName: "animalZone" + zone.player.index
                                x: 3
                                y: 3
                                width: parent.width - 6
                                height: Math.max(0, parent.height - y - 3)
                                clip: true
                                flickableDirection: Flickable.HorizontalAndVerticalFlick
                                interactive: contentWidth > width || contentHeight > height
                                contentWidth: Math.max(width, animalGrid.x + animalGrid.implicitWidth +
                                                       (zone.horizontalSeat ? hibernationOverhang :
                                                        zone.relativeSeat === 1 ? pairExtension : 0))
                                contentHeight: Math.max(height, animalGrid.y + animalGrid.implicitHeight +
                                                        (zone.horizontalSeat ? (zone.relativeSeat === 2 ? pairExtension : 0) :
                                                         hibernationOverhang))
                                onContentWidthChanged: {
                                    if (zone.relativeSeat === 1)
                                        contentX = Math.max(0, contentWidth - width)
                                }
                                onContentHeightChanged: {
                                    if (zone.relativeSeat === 2)
                                        contentY = Math.max(0, contentHeight - height)
                                }
                                property int pairCount: zone.player.pairs ? zone.player.pairs.length : 0
                                property bool hasHibernationCard: {
                                    for (var i = 0; i < zone.player.animals.length; ++i) {
                                        var traits = zone.player.animals[i].traits
                                        for (var j = 0; j < traits.length; ++j)
                                            if (traits[j].trait === "Спячка" && traits[j].propertyIndex === 0)
                                                return true
                                    }
                                    return false
                                }
                                property int maxTraits: {
                                    var maximum = 0
                                    for (var i = 0; i < zone.player.animals.length; ++i) {
                                        var traits = zone.player.animals[i].traits
                                        var count = 0
                                        for (var j = 0; j < traits.length; ++j)
                                            if (traits[j].partnerId === undefined) ++count
                                        maximum = Math.max(maximum, count)
                                    }
                                    return maximum
                                }
                                property real cardHeight: Math.max(0, table.width * 0.19 - 6)
                                property real cardWidth: cardHeight * 612 / 923
                                property real pairExtension: pairCount > 0 ? cardHeight * 0.5 : 0
                                property real hibernationOverhang: hasHibernationCard ? (cardHeight - cardWidth) / 2 : 0
                                Grid {
                                    id: animalGrid
                                    x: zone.horizontalSeat ? animalsView.hibernationOverhang :
                                       zone.relativeSeat === 3 ? animalsView.pairExtension : 0
                                    y: zone.horizontalSeat ? (zone.relativeSeat === 0 ? animalsView.pairExtension : 0) :
                                       animalsView.hibernationOverhang
                                    z: 2
                                    columns: zone.horizontalSeat ? Math.max(1, animalRepeater.count) : 1
                                    spacing: 3
                                    Repeater {
                                        id: animalRepeater
                                        model: zone.player.animals
                                        delegate: Item {
                                            id: animalSlot
                                            property var animal: modelData
                                            property alias card: animalCard
                                            width: zone.horizontalSeat ? animalsView.cardWidth :
                                                   animalsView.cardHeight * (1 + animalsView.maxTraits * 0.18)
                                            height: zone.horizontalSeat ?
                                                    animalsView.cardHeight * (1 + animalsView.maxTraits * 0.18) :
                                                    animalsView.cardWidth
                                            AnimalCard {
                                                lightTheme: app.lightTheme
                                                id: animalCard
                                                objectName: "animalCard" + animalSlot.animal.id
                                                x: zone.horizontalSeat ? (parent.width - width) / 2 :
                                                   zone.relativeSeat === 1 ? parent.width - width / 2 - height / 2 :
                                                                            height / 2 - width / 2
                                                y: zone.horizontalSeat ? (zone.relativeSeat === 2 ? parent.height - height : 0) :
                                                   (parent.height - height) / 2
                                                width: animalsView.cardWidth
                                                cardHeight: animalsView.cardHeight
                                                height: cardHeight + stackTraits.length * traitStep
                                                rotation: zone.cardRotation
                                                animal: animalSlot.animal
                                                attackerHighlighted: defenseDice.active ? animal.id === defenseDice.attacker :
                                                                     page.defenseActive && animal.id === game.defense.attacker
                                                defenseTargetHighlighted: defenseDice.active ? animal.id === defenseDice.target :
                                                    page.defenseActive && (animal.id === game.defense.target ||
                                                     (page.defenseChoice === "mimic" && page.isMimicTarget(animal.id)))
                                                highlightedTraitIds: page.defenseTraitIds(animal)
                                                attackDragEnabled: game.phase === "feeding" && !page.defensePending &&
                                                                   zone.player.index === game.activePlayer
                                                onClicked: page.inspectOrAttack(animal)
                                                onDragStarted: { page.attackAnimal = animal; page.moveAttack(x, y) }
                                                onDragMoved: page.moveAttack(x, y)
                                                onDragReleased: {
                                                    page.moveAttack(x, y)
                                                    var sourceId = animal.id
                                                    page.attackAnimal = null
                                                    page.performAttack(sourceId, page.animalAt(page.attackX, page.attackY))
                                                }
                                                onDragCancelled: page.attackAnimal = null
                                            }
                                        }
                                    }
                                }
                                Repeater {
                                    model: zone.player.pairs || []
                                    delegate: Item {
                                        id: pairLink
                                        objectName: "pairLink" + modelData.id
                                        property var firstAnimal: zone.animalItem(modelData.firstId)
                                        property var secondAnimal: zone.animalItem(modelData.secondId)
                                        property point firstCenter: zone.animalCenter(firstAnimal)
                                        property point secondCenter: zone.animalCenter(secondAnimal)
                                        width: animalsView.contentWidth
                                        height: animalsView.contentHeight
                                        visible: firstAnimal !== null && secondAnimal !== null
                                        z: 3
                                        property real centerX: (firstCenter.x + secondCenter.x) / 2 +
                                                               (zone.relativeSeat === 1 ? 1 : zone.relativeSeat === 3 ? -1 : 0) * animalsView.cardHeight / 2
                                        property real centerY: (firstCenter.y + secondCenter.y) / 2 +
                                                               (zone.relativeSeat === 2 ? 1 : zone.relativeSeat === 0 ? -1 : 0) * animalsView.cardHeight / 2
                                        HandCard {
                                            lightTheme: app.lightTheme
                                            objectName: "pairCard" + modelData.id
                                            x: pairLink.centerX - width / 2
                                            y: pairLink.centerY - height / 2
                                            width: animalsView.cardWidth
                                            height: animalsView.cardHeight
                                            card: modelData
                                            selected: page.defenseChoice === "tail" &&
                                                      firstAnimal && secondAnimal &&
                                                      (page.defenseTraitIds(firstAnimal.animal).indexOf(modelData.id) >= 0 ||
                                                       page.defenseTraitIds(secondAnimal.animal).indexOf(modelData.id) >= 0)
                                            rotation: zone.cardRotation + (modelData.propertyIndex === 1 ? 180 : 0)
                                            symbiosisPointsRight: page.pointsRightOnCard(rotation,
                                                                                         pairLink.firstCenter,
                                                                                         pairLink.secondCenter)
                                            interactive: false
                                        }
                                    }
                                }
                                Text {
                                    anchors.centerIn: parent
                                    visible: animalRepeater.count === 0
                                    width: parent.width - 4
                                    text: app.tr("Нет животных", "No animals")
                                    horizontalAlignment: Text.AlignHCenter
                                    wrapMode: Text.Wrap
                                    font.pixelSize: Math.max(9, Math.min(page.unit, table.width * 0.027))
                                    color: Theme.secondaryColor
                                }
                            }
                        }
                    }

                    MouseArea {
                        anchors.fill: parent
                        z: 4
                        preventStealing: true
                        property var hit: null
                        property real startX: 0
                        property real startY: 0
                        property real startContentX: 0
                        property real startContentY: 0
                        property bool moved: false
                        property bool attacking: false
                        onPressed: {
                            var p = mapToItem(page, mouse.x, mouse.y)
                            hit = page.animalHitAt(p.x, p.y)
                            if (!hit) {
                                mouse.accepted = false
                                return
                            }
                            startX = mouse.x
                            startY = mouse.y
                            startContentX = hit.view.contentX
                            startContentY = hit.view.contentY
                            moved = false
                            attacking = game.phase === "feeding" && !page.defensePending && hit.owner === game.activePlayer
                        }
                        onPositionChanged: {
                            if (!pressed || !hit)
                                return
                            var dx = mouse.x - startX
                            var dy = mouse.y - startY
                            if (!moved && Math.abs(dx) + Math.abs(dy) > 8) {
                                moved = true
                                if (attacking)
                                    page.attackAnimal = hit.card.animal
                            }
                            if (!moved)
                                return
                            if (attacking) {
                                var p = mapToItem(null, mouse.x, mouse.y)
                                page.moveAttack(p.x, p.y)
                            } else {
                                hit.view.contentX = Math.max(0, Math.min(hit.view.contentWidth - hit.view.width,
                                                                        startContentX - dx))
                                hit.view.contentY = Math.max(0, Math.min(hit.view.contentHeight - hit.view.height,
                                                                        startContentY - dy))
                            }
                        }
                        onReleased: {
                            if (!hit)
                                return
                            if (moved && attacking) {
                                var p = mapToItem(null, mouse.x, mouse.y)
                                page.moveAttack(p.x, p.y)
                                var sourceId = hit.card.animal.id
                                page.attackAnimal = null
                                page.performAttack(sourceId, page.animalAt(page.attackX, page.attackY))
                            } else if (!moved) {
                                page.inspectOrAttack(hit.card.animal)
                            }
                            hit = null
                        }
                        onCanceled: {
                            if (attacking)
                                page.attackAnimal = null
                            hit = null
                        }
                    }
                }

                }

                Rectangle {
                    id: sidebar
                    objectName: "handArea"
                    x: page.landscape ? boardViewport.x + boardViewport.width + page.gap : page.gap
                    y: page.landscape ? page.gap : boardViewport.y + boardViewport.height + page.gap
                    width: Math.max(0, parent.width - x - page.gap)
                    height: Math.max(0, parent.height - y - page.gap)
                    color: "transparent"
                    clip: true

                    SilicaFlickable {
                        id: handView
                        objectName: "handView"
                        anchors.fill: parent
                        anchors.margins: page.gap
                        contentHeight: sidebarContent.height
                        contentWidth: width
                        flickableDirection: Flickable.VerticalFlick
                        onContentHeightChanged: {
                            if (page.landscape && game.phase === "feeding" && !page.draggingFood &&
                                    !moving && !flicking)
                                contentY = Math.max(0, contentHeight - height)
                        }
                        clip: true
                        property real cardHeight: Math.max(100, Math.min(page.height * 0.40, width * 1.35))
                        property real cardWidth: cardHeight * 612 / 923
                        PullDownMenu {
                            MenuItem {
                                visible: page.selectedPirate >= 0 || page.selectedAttacker >= 0
                                text: app.tr("Отменить выбор", "Cancel selection")
                                onClicked: {
                                    page.selectedPirate = -1
                                    page.selectedAttacker = -1
                                }
                            }
                            MenuItem {
                                objectName: "finishTurn"
                                visible: game.phase === "development" || game.phase === "feeding"
                                enabled: !page.defensePending &&
                                         (game.phase !== "feeding" || game.feedingActionDone || game.foodSupply <= 0 || !game.activePlayerHungry)
                                text: game.phase === "feeding" && game.feedingActionDone ? app.tr("Завершить ход", "End turn") : app.tr("Пас", "Pass")
                                onClicked: {
                                    app.selectedCardIndex = -1
                                    if (game.phase === "development")
                                        game.passDevelopment()
                                    else
                                        game.passFeeding()
                                }
                            }
                            MenuItem {
                                visible: game.phase === "result" && !game.gameFinished
                                text: app.tr("Следующий раунд", "Next round")
                                onClicked: game.nextRound()
                            }
                            MenuItem {
                                visible: game.phase === "result" && game.gameFinished
                                text: app.tr("Новая игра", "New game")
                                onClicked: {
                                    game.resetGame()
                                    pageStack.navigateBack()
                                }
                            }
                        }
                        Column {
                            id: sidebarContent
                            width: handView.width
                            spacing: page.gap
                            Item {
                                id: menuSpace
                                width: parent.width
                                height: Math.max(24, page.gap * 3)
                            }
                            Text {
                                id: persistenceMessage
                                width: parent.width
                                visible: game.persistenceError.length > 0
                                text: app.message(game.persistenceError)
                                color: app.lightTheme ? "#9b271c" : "#ff9d8b"
                                font.pixelSize: page.unit
                                wrapMode: Text.Wrap
                            }
                            Rectangle {
                                objectName: "defenseNotice"
                                visible: page.defenseActive && page.defenseReady
                                width: parent.width
                                height: visible ? defenseNoticeContent.height + page.gap * 2 : 0
                                radius: page.gap
                                color: app.lightTheme ? "#e2eee2" : "#202820"
                                Column {
                                    id: defenseNoticeContent
                                    width: parent.width - page.gap * 2
                                    x: page.gap
                                    y: page.gap
                                    spacing: page.gap
                                    Text {
                                        objectName: "defenseNoticeText"
                                        width: parent.width
                                        color: app.lightTheme ? "#102816" : "white"
                                        font.pixelSize: page.unit
                                        wrapMode: Text.Wrap
                                        text: page.defenseChoice === "mimic"
                                              ? app.tr("Выберите подсвеченное животное для мимикрии.", "Select a highlighted animal for mimicry.")
                                              : page.defenseChoice === "tail"
                                                ? app.tr("Выберите свойство, которое хотите сбросить.", "Select a trait to discard.")
                                                : app.tr("На животное напали. Нажмите на него и выберите защитное свойство.", "An animal is under attack. Tap it and select a defensive trait.")
                                    }
                                    Button {
                                        objectName: "defenseCancel"
                                        width: parent.width
                                        visible: page.defenseReady && page.defenseChoice === "mimic"
                                        text: app.tr("Отменить выбор", "Cancel selection")
                                        onClicked: page.defenseChoice = ""
                                    }
                                }
                            }
                            Grid {
                                id: handGrid
                                objectName: "handGrid"
                                visible: game.phase === "development"
                                width: parent.width
                                height: visible ? implicitHeight : 0
                                columns: Math.max(1, Math.floor((width + page.gap) / (handView.cardWidth + page.gap)))
                                spacing: page.gap
                                Repeater {
                                    model: game.hand
                                    delegate: HandCard {
                                        lightTheme: app.lightTheme
                                        width: handView.cardWidth
                                        height: handView.cardHeight
                                        card: modelData
                                        objectName: "handCard" + index
                                        symbiosisPointsRight: page.symbiosisPointsRight(modelData.id)
                                        selected: app.selectedCardIndex === index
                                        selectedProperty: app.selectedProperty
                                        animateIllustration: selected && pageStack.currentPage === page
                                        onPressedAt: page.beginCardGesture(index, propertyIndex, x, y)
                                        onMovedAt: page.moveCardGesture(x, y)
                                        onReleasedAt: page.endCardGesture(x, y)
                                        onCancelled: { page.draggingCard = false; page.dragCard = null }
                                    }
                                }
                            }
                            Item {
                                id: foodGrid
                                objectName: "foodTokens"
                                visible: game.phase === "feeding" && !page.defensePending
                                width: parent.width
                                height: visible ? (page.landscape ? Math.max(implicitHeight, availableHeight) : implicitHeight) : 0
                                property real tokenSize: Math.max(24, Math.min(42, handView.width / 4))
                                property int availableColumns: Math.max(1, Math.floor((width + page.gap) / (tokenSize + page.gap)))
                                property real availableHeight: Math.max(0, handView.height - menuSpace.height - page.gap -
                                    (persistenceMessage.visible ? persistenceMessage.height + page.gap : 0))
                                property int rows: page.landscape
                                                   ? Math.max(1, Math.floor((availableHeight + page.gap) / (tokenSize + page.gap)),
                                                              Math.ceil(game.foodSupply / availableColumns))
                                                   : Math.ceil(game.foodSupply / availableColumns)
                                property int usedRows: page.landscape ? Math.min(rows, game.foodSupply) : rows
                                implicitHeight: Math.max(0, usedRows * (tokenSize + page.gap) - page.gap)
                                Repeater {
                                    model: game.phase === "feeding" ? game.foodSupply : 0
                                    delegate: Rectangle {
                                        objectName: "foodToken" + index
                                        width: foodGrid.tokenSize
                                        height: width
                                        x: (page.landscape ? Math.floor(index / foodGrid.rows) : index % foodGrid.availableColumns) *
                                           (width + page.gap)
                                        y: page.landscape ? foodGrid.height - height - (index % foodGrid.rows) * (height + page.gap) :
                                                           Math.floor(index / foodGrid.availableColumns) * (height + page.gap)
                                        radius: width / 2
                                        color: "#e4f6e8"
                                        border.color: "#647d68"
                                        MouseArea {
                                            anchors.fill: parent
                                            preventStealing: true
                                            onPressed: {
                                                var p = mapToItem(null, mouse.x, mouse.y)
                                                page.moveFood(p.x, p.y)
                                                page.draggingFood = true
                                            }
                                            onPositionChanged: {
                                                if (pressed) {
                                                    var p = mapToItem(null, mouse.x, mouse.y)
                                                    page.moveFood(p.x, p.y)
                                                }
                                            }
                                            onReleased: {
                                                var p = mapToItem(null, mouse.x, mouse.y)
                                                page.endFood(p.x, p.y)
                                            }
                                            onCanceled: page.draggingFood = false
                                        }
                                    }
                                }
                            }
                            Text {
                                width: parent.width
                                visible: game.phase === "result"
                                text: game.gameFinished ? app.tr("Игра завершена", "Game over") : app.tr("Раунд завершён", "Round complete")
                                color: Theme.primaryColor
                                font.bold: true
                                font.pixelSize: page.unit * 1.2
                            }
                            Repeater {
                                model: game.phase === "result" ? game.players : []
                                delegate: Text {
                                    width: sidebarContent.width
                                    text: (modelData.winner ? "★ " : "") + app.playerName(modelData.name) + ": " + modelData.score + app.tr(" очков · ", " points · ") +
                                          modelData.animals.length + app.tr(" выживших · снос: ", " survivors · discard: ") + modelData.discardCount
                                    color: Theme.primaryColor
                                    wrapMode: Text.Wrap
                                    font.pixelSize: page.unit
                                }
                            }
                        }
                        VerticalScrollDecorator {}
                    }
                }

                HandCard {
                    id: draggedCard
                    lightTheme: app.lightTheme
                    z: 8
                    visible: page.draggingCard && page.dragCard !== null
                    x: page.dragX - width / 2
                    y: page.dragY - height / 2
                    width: Math.min(boardViewport.width * 0.23, handView.cardWidth)
                    height: width * 1385 / 918
                    card: page.dragCard
                    symbiosisPointsRight: !!card && page.symbiosisPointsRight(card.id)
                    selected: true
                    selectedProperty: page.dragProperty
                    interactive: false
                    rotation: -3
                    scale: 1.05
                    Behavior on x { NumberAnimation { duration: 50; easing.type: Easing.OutQuad } }
                    Behavior on y { NumberAnimation { duration: 50; easing.type: Easing.OutQuad } }
                }
                Rectangle {
                    z: 8
                    visible: page.draggingFood
                    x: page.foodX - width / 2
                    y: page.foodY - height / 2
                    width: 36
                    height: width
                    radius: width / 2
                    color: "#e4f6e8"
                    border.color: "#647d68"
                }
                AnimalCard {
                    lightTheme: app.lightTheme
                    z: 8
                    visible: page.attackAnimal !== null
                    x: page.attackX - width / 2
                    y: page.attackY - height / 2
                    width: Math.min(100, boardViewport.width * 0.16)
                    height: cardHeight + (animal ? animal.traits.length : 0) * traitStep
                    animal: page.attackAnimal
                    interactive: false
                }
                Item {
                    id: botPlayback
                    objectName: "botPlayback"
                    anchors.fill: parent
                    z: 15
                    visible: app.botActionCurrent !== null
                    property real progress: 0
                    property point origin: Qt.point(0, 0)
                    property point destination: Qt.point(0, 0)
                    property int cardRotation: 0
                    property bool symbiosisPointsRight: false
                    property real cardWidth: Math.max(1, boardViewport.width * 0.12)
                    property var action: app.botActionCurrent
                    function prepare() {
                        if (!action)
                            return
                        var seat = page.seatForPlayer(action.player)
                        if (!seat) {
                            console.error("Не найдена зона бота:", action.player)
                            app.finishBotPlayback()
                            return
                        }
                        var edgeX = seat.relativeSeat === 1 ? table.width :
                                    seat.relativeSeat === 3 ? 0 : table.width / 2
                        var edgeY = seat.relativeSeat === 0 ? 0 :
                                    seat.relativeSeat === 2 ? table.height : table.height / 2
                        origin = table.mapToItem(page, edgeX, edgeY)
                        cardRotation = seat.cardRotation + (action.propertyIndex === 1 ? 180 : 0)
                        cardWidth = seat.cardsView.cardWidth
                        symbiosisPointsRight = false
                        var target = page.pointForAnimal(action.target)
                        if (action.kind === "animal")
                            target = page.pointForNewAnimal(seat)
                        if (action.kind === "pair") {
                            var second = page.pointForAnimal(action.second)
                            if (target && second) {
                                symbiosisPointsRight = page.pointsRightOnCard(cardRotation, target, second)
                                target = Qt.point((target.x + second.x) / 2, (target.y + second.y) / 2)
                            }
                        }
                        if (!target)
                            target = page.pointForNewAnimal(seat)
                        destination = target
                        if (action.kind === "food") {
                            var source = action.source >= 0 ? page.pointForAnimal(action.source) : null
                            if (source && action.source === action.target)
                                origin = Qt.point(source.x + cardWidth * 0.35,
                                                  source.y - cardWidth * 0.6)
                            else if (source)
                                origin = source
                            else if (action.fromSupply && foodGrid.visible)
                                origin = foodGrid.mapToItem(page, foodGrid.tokenSize / 2, foodGrid.tokenSize / 2)
                            else
                                origin = table.mapToItem(page, table.width / 2, table.height / 2)
                        }
                        botMotion.restart()
                    }
                    MouseArea { anchors.fill: parent }
                    HandCard {
                        lightTheme: app.lightTheme
                        visible: botPlayback.action &&
                                 (botPlayback.action.kind === "trait" || botPlayback.action.kind === "pair")
                        width: botPlayback.cardWidth
                        height: width * 923 / 612
                        x: botPlayback.origin.x + (botPlayback.destination.x - botPlayback.origin.x) * botPlayback.progress - width / 2
                        y: botPlayback.origin.y + (botPlayback.destination.y - botPlayback.origin.y) * botPlayback.progress - height / 2
                        card: botPlayback.action && botPlayback.action.card ? botPlayback.action.card : null
                        rotation: botPlayback.cardRotation
                        symbiosisPointsRight: botPlayback.symbiosisPointsRight
                        interactive: false
                    }
                    Rectangle {
                        visible: botPlayback.action && botPlayback.action.kind === "animal"
                        width: botPlayback.cardWidth
                        height: width * 923 / 612
                        x: botPlayback.origin.x + (botPlayback.destination.x - botPlayback.origin.x) * botPlayback.progress - width / 2
                        y: botPlayback.origin.y + (botPlayback.destination.y - botPlayback.origin.y) * botPlayback.progress - height / 2
                        rotation: botPlayback.cardRotation
                        radius: width * 0.05
                        color: app.lightTheme ? "#e4ffe9" : "#001b0c"
                        clip: true
                        CreatureArt { anchors.fill: parent; lightTheme: app.lightTheme }
                    }
                    Rectangle {
                        visible: botPlayback.action && botPlayback.action.kind === "food"
                        width: Math.max(8, Math.min(20, botPlayback.cardWidth * 0.16))
                        height: width
                        radius: width / 2
                        x: botPlayback.origin.x + (botPlayback.destination.x - botPlayback.origin.x) * botPlayback.progress - width / 2
                        y: botPlayback.origin.y + (botPlayback.destination.y - botPlayback.origin.y) * botPlayback.progress - height / 2
                        color: botPlayback.action && botPlayback.action.light ? "#e4f6e8" : "#354b3a"
                        border.color: "#8bbc95"
                    }
                    SequentialAnimation {
                        id: botMotion
                        NumberAnimation {
                            target: botPlayback
                            property: "progress"
                            from: 0
                            to: 1
                            duration: 650
                            easing.type: Easing.InOutQuad
                        }
                        ScriptAction { script: app.finishBotPlayback() }
                    }
                }
                Timer {
                    id: botAnimationStart
                    interval: 50
                    onTriggered: botPlayback.prepare()
                }
                Rectangle {
                    id: feedback
                    z: 9
                    anchors.horizontalCenter: boardViewport.horizontalCenter
                    anchors.verticalCenter: boardViewport.verticalCenter
                    width: feedbackText.implicitWidth + page.gap * 4
                    height: feedbackText.implicitHeight + page.gap * 2
                    radius: height / 2
                    color: app.lightTheme ? "#dde0f2e3" : "#dd385c3e"
                    opacity: 0
                    Text {
                        id: feedbackText
                        anchors.centerIn: parent
                        text: app.message(page.dropNotice)
                        font.pixelSize: page.unit
                        color: app.lightTheme ? "#102816" : "white"
                    }
                    SequentialAnimation {
                        id: dropFeedback
                        NumberAnimation { target: feedback; property: "opacity"; to: 1; duration: 150 }
                        PauseAnimation { duration: 700 }
                        NumberAnimation { target: feedback; property: "opacity"; to: 0; duration: 400 }
                    }
                }

                Item {
                    id: defenseDice
                    objectName: "defenseDice"
                    anchors.fill: parent
                    z: 14
                    visible: active
                    property bool active: false
                    property bool rolling: false
                    property bool finishing: false
                    property int face: 1
                    property int result: 0
                    property int attacker: -1
                    property int target: -1
                    property int beforeViewedPlayer: -1
                    property var beforePlayers: []
                    function startRoll() {
                        beforePlayers = game.players
                        beforeViewedPlayer = page.displayedActivePlayer
                        attacker = game.defense.attacker
                        target = game.defense.target
                        active = true
                        result = game.rollFastDefense()
                        if (result < 1 || result > 6) {
                            active = false
                            page.dropNotice = game.status
                            dropFeedback.restart()
                            botPlaybackSchedule.restart()
                            return
                        }
                        defenseDiceAnimation.start()
                    }
                    MouseArea { anchors.fill: parent }
                    Item {
                        id: defenseDieMotion
                        property point center: boardViewport.mapToItem(defenseDice, boardViewport.width / 2, boardViewport.height / 2)
                        x: center.x - width / 2
                        y: center.y - height / 2
                        width: Math.min(100, defenseDice.width * 0.17, defenseDice.height * 0.19)
                        height: width
                        Rectangle {
                            id: defenseDie
                            objectName: "defenseDie"
                            property int value: defenseDice.rolling ? defenseDice.face : defenseDice.result
                            anchors.fill: parent
                            radius: width * 0.17
                            rotation: defenseDice.rolling ? defenseDieMotion.rotation * 1.1 : 0
                            gradient: Gradient {
                                GradientStop { position: 0; color: app.lightTheme ? "#def4e3" : "#123d23" }
                                GradientStop { position: 1; color: app.lightTheme ? "#b6dfc0" : "#001409" }
                            }
                            border.color: "#72b885"
                            border.width: 1
                            Repeater {
                                model: 9
                                delegate: Item {
                                    property int dieValue: defenseDie.value
                                    visible: (index === 4 && (dieValue === 1 || dieValue === 3 || dieValue === 5)) ||
                                             ((index === 0 || index === 8) && dieValue >= 2) ||
                                             ((index === 2 || index === 6) && dieValue >= 4) ||
                                             ((index === 3 || index === 5) && dieValue === 6)
                                    width: defenseDie.width * 0.14
                                    height: width
                                    x: defenseDie.width * (0.25 + (index % 3) * 0.25) - width / 2
                                    y: defenseDie.height * (0.25 + Math.floor(index / 3) * 0.25) - height / 2
                                    Rectangle {
                                        anchors.centerIn: parent
                                        width: parent.width * 2.5
                                        height: width
                                        radius: width / 2
                                        color: app.lightTheme ? "#20206130" : "#20a8ffba"
                                    }
                                    Rectangle {
                                        anchors.centerIn: parent
                                        width: parent.width * 1.6
                                        height: width
                                        radius: width / 2
                                        color: app.lightTheme ? "#65347c43" : "#65bcffca"
                                    }
                                    Rectangle {
                                        anchors.fill: parent
                                        radius: width / 2
                                        color: app.lightTheme ? "#163d20" : "#e1ffe8"
                                    }
                                }
                            }
                        }
                    }
                    Timer {
                        interval: 75
                        repeat: true
                        running: defenseDice.rolling
                        onTriggered: defenseDice.face = 1 + Math.floor(Math.random() * 6)
                    }
                    SequentialAnimation {
                        id: defenseDiceAnimation
                        ScriptAction { script: defenseDice.rolling = true }
                        ParallelAnimation {
                            SequentialAnimation {
                                NumberAnimation { target: defenseDieMotion; property: "rotation"; to: 24; duration: 250; easing.type: Easing.OutQuad }
                                NumberAnimation { target: defenseDieMotion; property: "rotation"; to: -18; duration: 450; easing.type: Easing.InOutQuad }
                                NumberAnimation { target: defenseDieMotion; property: "rotation"; to: 9; duration: 350; easing.type: Easing.InOutQuad }
                                NumberAnimation { target: defenseDieMotion; property: "rotation"; to: 0; duration: 350; easing.type: Easing.OutBounce }
                            }
                            SequentialAnimation {
                                NumberAnimation { target: defenseDieMotion; property: "scale"; to: 1.18; duration: 450; easing.type: Easing.OutQuad }
                                NumberAnimation { target: defenseDieMotion; property: "scale"; to: 0.92; duration: 450; easing.type: Easing.InOutQuad }
                                NumberAnimation { target: defenseDieMotion; property: "scale"; to: 1; duration: 500; easing.type: Easing.OutBounce }
                            }
                        }
                        ScriptAction { script: defenseDice.rolling = false }
                        PauseAnimation { duration: 1000 }
                        ScriptAction {
                            script: {
                                defenseDice.finishing = true
                                defenseDice.active = false
                                defenseDice.finishing = false
                                botPlaybackSchedule.restart()
                            }
                        }
                    }
                }

                Rectangle {
                    id: diceOverlay
                    objectName: "diceOverlay"
                    anchors.fill: parent
                    visible: game.phase === "roll" && !app.botActionCurrent
                    color: app.lightTheme ? "#e6edf9ef" : "#e6001009"
                    z: 12
                    property bool rolling: false
                    property int firstFace: 1
                    property int secondFace: 1
                    property var results: game.foodRoll.length ? game.foodRoll.split(" + ") : []
                    property int diceCount: game.playerCount === 2 ? 1 : 2
                    MouseArea { anchors.fill: parent }
                    Column {
                        anchors.centerIn: parent
                        width: Math.min(parent.width * 0.88, 520)
                        spacing: page.gap * 2
                        Text {
                            width: parent.width
                            text: app.tr("Бросьте кубики для кормовой базы", "Roll dice for the food supply")
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.Wrap
                            color: app.lightTheme ? "#102816" : "white"
                            font.pixelSize: page.unit * 1.4
                        }
                        Row {
                            id: diceRow
                            anchors.horizontalCenter: parent.horizontalCenter
                            spacing: page.gap * 2
                            Repeater {
                                model: diceOverlay.diceCount
                                delegate: Rectangle {
                                    objectName: "foodDie" + index
                                    property int value: diceOverlay.rolling
                                                        ? (index === 0 ? diceOverlay.firstFace : diceOverlay.secondFace)
                                                        : diceOverlay.results.length > index
                                                          ? Number(diceOverlay.results[index]) : 1
                                    width: Math.min(100, diceOverlay.width * 0.17, diceOverlay.height * 0.19)
                                    height: width
                                    radius: width * 0.17
                                    rotation: diceOverlay.rolling ? diceRow.rotation * (index === 0 ? 1.1 : -1.1) : 0
                                    gradient: Gradient {
                                        GradientStop { position: 0; color: app.lightTheme ? "#def4e3" : "#123d23" }
                                        GradientStop { position: 1; color: app.lightTheme ? "#b6dfc0" : "#001409" }
                                    }
                                    border.color: "#72b885"
                                    border.width: 1
                                    Repeater {
                                        model: 9
                                        delegate: Item {
                                            property int face: parent.value
                                            visible: (index === 4 && (face === 1 || face === 3 || face === 5)) ||
                                                     ((index === 0 || index === 8) && face >= 2) ||
                                                     ((index === 2 || index === 6) && face >= 4) ||
                                                     ((index === 3 || index === 5) && face === 6)
                                            width: parent.width * 0.14
                                            height: width
                                            x: parent.width * (0.25 + (index % 3) * 0.25) - width / 2
                                            y: parent.height * (0.25 + Math.floor(index / 3) * 0.25) - height / 2
                                            Rectangle {
                                                anchors.centerIn: parent
                                                width: parent.width * 2.5
                                                height: width
                                                radius: width / 2
                                                color: app.lightTheme ? "#20206130" : "#20a8ffba"
                                            }
                                            Rectangle {
                                                anchors.centerIn: parent
                                                width: parent.width * 1.6
                                                height: width
                                                radius: width / 2
                                                color: app.lightTheme ? "#65347c43" : "#65bcffca"
                                            }
                                            Rectangle {
                                                anchors.fill: parent
                                                radius: width / 2
                                                color: app.lightTheme ? "#163d20" : "#e1ffe8"
                                            }
                                        }
                                    }
                                }
                            }
                            Text {
                                visible: game.playerCount !== 3
                                anchors.verticalCenter: parent.verticalCenter
                                text: "+ 2"
                                color: app.lightTheme ? "#163d20" : "#e1eee0"
                                font.pixelSize: page.unit * 1.8
                                font.bold: true
                            }
                        }
                        Text {
                            width: parent.width
                            visible: game.foodRoll.length > 0 && !diceOverlay.rolling
                            text: app.tr("Кормовая база: ", "Food supply: ") + game.foodSupply
                            horizontalAlignment: Text.AlignHCenter
                            color: app.lightTheme ? "#163d20" : "#e1eee0"
                            font.pixelSize: page.unit * 1.2
                        }
                        Button {
                            objectName: "rollFoodButton"
                            anchors.horizontalCenter: parent.horizontalCenter
                            enabled: !diceAnimation.running
                            text: game.foodRoll.length ? app.tr("Продолжить", "Continue") : app.tr("Бросить кубики", "Roll dice")
                            onClicked: {
                                if (game.foodRoll.length)
                                    game.finishFoodRoll()
                                else if (game.rollFood())
                                    diceAnimation.start()
                            }
                        }
                    }
                    Timer {
                        interval: 75
                        repeat: true
                        running: diceOverlay.rolling
                        onTriggered: {
                            diceOverlay.firstFace = 1 + Math.floor(Math.random() * 6)
                            diceOverlay.secondFace = 1 + Math.floor(Math.random() * 6)
                        }
                    }
                    SequentialAnimation {
                        id: diceAnimation
                        ScriptAction { script: diceOverlay.rolling = true }
                        ParallelAnimation {
                            SequentialAnimation {
                                NumberAnimation { target: diceRow; property: "rotation"; to: 24; duration: 250; easing.type: Easing.OutQuad }
                                NumberAnimation { target: diceRow; property: "rotation"; to: -18; duration: 450; easing.type: Easing.InOutQuad }
                                NumberAnimation { target: diceRow; property: "rotation"; to: 9; duration: 350; easing.type: Easing.InOutQuad }
                                NumberAnimation { target: diceRow; property: "rotation"; to: 0; duration: 350; easing.type: Easing.OutBounce }
                            }
                            SequentialAnimation {
                                NumberAnimation { target: diceRow; property: "scale"; to: 1.18; duration: 450; easing.type: Easing.OutQuad }
                                NumberAnimation { target: diceRow; property: "scale"; to: 0.92; duration: 450; easing.type: Easing.InOutQuad }
                                NumberAnimation { target: diceRow; property: "scale"; to: 1; duration: 500; easing.type: Easing.OutBounce }
                            }
                        }
                        ScriptAction { script: diceOverlay.rolling = false }
                        PauseAnimation { duration: 1000 }
                        ScriptAction { script: game.finishFoodRoll() }
                    }
                }

                Rectangle {
                    objectName: "piracyOverlay"
                    anchors.fill: parent
                    visible: page.piracyTarget !== null
                    color: app.lightTheme ? "#bbffffff" : "#bb000000"
                    z: 10
                    Column {
                        anchors.centerIn: parent
                        width: Math.min(parent.width * 0.9, Theme.dp(500))
                        spacing: page.gap
                        Text {
                            width: parent.width
                            text: app.tr("Какую фишку забрать?", "Which token should be taken?")
                            horizontalAlignment: Text.AlignHCenter
                            color: app.lightTheme ? "#102816" : "white"
                            font.pixelSize: page.unit * 1.3
                        }
                        Button {
                            anchors.horizontalCenter: parent.horizontalCenter
                            text: app.tr("Светлую", "Light")
                            enabled: page.piracyTarget && page.piracyTarget.lightFood > 0
                            onClicked: page.stealSelectedFood(true)
                        }
                        Button {
                            anchors.horizontalCenter: parent.horizontalCenter
                            text: app.tr("Тёмную", "Dark")
                            enabled: page.piracyTarget && page.piracyTarget.darkFood > 0
                            onClicked: page.stealSelectedFood(false)
                        }
                        Button {
                            anchors.horizontalCenter: parent.horizontalCenter
                            text: app.tr("Отмена", "Cancel")
                            onClicked: { page.piracyTarget = null; page.selectedPirate = -1 }
                        }
                    }
                }
                Rectangle {
                    objectName: "fatOverlay"
                    anchors.fill: parent
                    visible: page.fatAnimal !== null
                    color: app.lightTheme ? "#bbffffff" : "#bb000000"
                    z: 11
                    SilicaFlickable {
                        anchors.fill: parent
                        contentHeight: fatColumn.height + page.gap * 4
                        Column {
                            id: fatColumn
                            anchors.horizontalCenter: parent.horizontalCenter
                            width: Math.min(parent.width * 0.9, Theme.dp(500))
                            spacing: page.gap
                            Text {
                                width: parent.width
                                text: app.tr("Сколько фишек жирового запаса использовать?", "How many fat tokens should be used?")
                                color: app.lightTheme ? "#102816" : "white"
                                wrapMode: Text.Wrap
                                horizontalAlignment: Text.AlignHCenter
                                font.pixelSize: page.unit * 1.3
                            }
                            Repeater {
                                model: {
                                    if (!page.fatAnimal) return 0
                                    var stored = 0
                                    for (var i = 0; i < page.fatAnimal.traits.length; ++i)
                                        if (page.fatAnimal.traits[i].fatStored) ++stored
                                    return Math.min(stored, page.fatAnimal.need - page.fatAnimal.food)
                                }
                                delegate: Button {
                                    objectName: "fatChoice" + (index + 1)
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: (index + 1).toString()
                                    onClicked: {
                                        var id = page.fatAnimal.id
                                        var count = index + 1
                                        var success = game.useFat(id, count)
                                        if (!success) {
                                            page.dropNotice = game.status
                                            dropFeedback.restart()
                                        }
                                        page.fatAnimal = null
                                    }
                                }
                            }
                            Button {
                                anchors.horizontalCenter: parent.horizontalCenter
                                text: app.tr("Отмена", "Cancel")
                                onClicked: page.fatAnimal = null
                            }
                        }
                        VerticalScrollDecorator {}
                    }
                }
                Rectangle {
                    anchors.fill: parent
                    visible: page.inspectedAnimal !== null
                    color: app.lightTheme ? "#bbffffff" : "#bb000000"
                    z: 9
                    MouseArea {
                        anchors.fill: parent
                        onClicked: {
                            page.inspectedAnimal = null
                            if (page.defenseChoice === "tail")
                                page.defenseChoice = ""
                        }
                    }
                    Rectangle {
                        anchors.centerIn: parent
                        width: Math.min(parent.width * 0.9, Theme.dp(600))
                        height: Math.min(parent.height * 0.85, traitColumn.height + page.gap * 4)
                        radius: page.gap
                        color: app.lightTheme ? "#e2eee2" : "#202820"
                        SilicaFlickable {
                            objectName: "traitDetailScroll"
                            anchors.fill: parent
                            anchors.margins: page.gap * 2
                            contentHeight: traitColumn.height
                            clip: true
                            Column {
                                id: traitColumn
                                width: parent.width
                                spacing: page.gap * 2
                                Text {
                                    width: parent.width
                                    text: page.defenseChoice === "tail"
                                          ? app.tr("Выберите свойство для сброса", "Select a trait to discard")
                                          : app.tr("Свойства животного", "Animal traits")
                                    color: app.lightTheme ? "#102816" : "white"
                                    font.bold: true
                                    font.pixelSize: page.unit * 1.3
                                }
                                Text {
                                    width: parent.width
                                    visible: page.inspectedAnimal && page.inspectedAnimal.traits.length === 0
                                    text: app.tr("Нет свойств", "No traits")
                                    color: app.lightTheme ? "#102816" : "white"
                                    font.pixelSize: page.unit
                                }
                                Grid {
                                    id: traitGrid
                                    objectName: "traitGrid"
                                    property real cardWidth: Math.min(traitColumn.width, Theme.dp(270))
                                    columns: traitColumn.width >= 2 * cardWidth + spacing ? 2 : 1
                                    width: columns * cardWidth + (columns - 1) * spacing
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    spacing: page.gap * 2
                                    Repeater {
                                        model: page.inspectedAnimal ? page.inspectedAnimal.traits : []
                                        delegate: Column {
                                            objectName: "traitDetail" + index
                                            width: traitGrid.cardWidth
                                            property string name: modelData.propertyIndex === 1
                                                                  ? modelData.secondaryTrait : modelData.trait
                                            spacing: page.gap
                                            HandCard {
                                                lightTheme: app.lightTheme
                                                objectName: "detailCard" + index
                                                width: parent.width
                                                height: width * 923 / 612
                                                card: modelData
                                                rotation: modelData.propertyIndex === 1 ? 180 : 0
                                                selected: page.traitUsable(page.inspectedAnimal, modelData)
                                                interactive: false
                                                Rectangle {
                                                    anchors.fill: parent
                                                    visible: page.traitUsable(page.inspectedAnimal, modelData)
                                                    color: "transparent"
                                                    radius: width * 0.05
                                                    border.width: 3
                                                    border.color: app.lightTheme ? "#246a34" : "#c5ffcf"
                                                }
                                                MouseArea {
                                                    objectName: "detailActivation" + index
                                                    anchors.fill: parent
                                                    enabled: page.traitUsable(page.inspectedAnimal, modelData)
                                                    onClicked: page.activateAnimalTrait(page.inspectedAnimal, modelData)
                                                }
                                            }
                                            Text {
                                                objectName: "traitPartner"
                                                width: parent.width
                                                visible: modelData.partnerId !== undefined
                                                text: visible ? app.tr("Связано с животным ", "Linked to animal ") + modelData.partnerId +
                                                      (parent.name === "Симбиоз"
                                                       ? (modelData.symbiont ? app.tr(" · симбионт", " · symbiont") : app.tr(" · защищено", " · protected")) : "") : ""
                                                color: app.lightTheme ? "#102816" : "white"
                                                wrapMode: Text.Wrap
                                                font.pixelSize: page.unit
                                            }
                                        }
                                    }
                                }
                                Button {
                                    anchors.horizontalCenter: parent.horizontalCenter
                                    text: page.defenseChoice === "tail" ? app.tr("Назад", "Back") : app.tr("Закрыть", "Close")
                                    onClicked: {
                                        if (page.defenseChoice === "tail")
                                            page.defenseChoice = ""
                                        else
                                            page.inspectedAnimal = null
                                    }
                                }
                            }
                            VerticalScrollDecorator {}
                        }
                    }
                }

                Rectangle {
                    objectName: "transferOverlay"
                    anchors.fill: parent
                    visible: !page.defenseDiceActive &&
                             ((game.phase === "transfer" && !app.botActionCurrent) ||
                              (page.defenseActive && !page.defenseReady))
                    color: app.lightTheme ? "#f2edf5ed" : "#f21b2520"
                    z: 10
                    Column {
                        anchors.centerIn: parent
                        width: Math.min(parent.width * 0.8, Theme.dp(500))
                        spacing: page.gap * 2
                        Text {
                            objectName: "transferTitle"
                            width: parent.width
                            text: app.tr("Передайте устройство\n", "Pass the device to\n") +
                                  (page.defenseActive && !page.defenseReady ? app.playerName(game.defense.owner) :
                                   game.players[game.activePlayer] ? app.playerName(game.players[game.activePlayer].name) : "")
                            color: app.lightTheme ? "#102816" : "#f3ead5"
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.Wrap
                            font.pixelSize: Math.max(18, page.unit * 1.5)
                        }
                        Text {
                            objectName: "transferHint"
                            width: parent.width
                            text: page.defenseActive && !page.defenseReady
                                  ? app.tr("Защита станет доступна после нажатия.", "Defense will be available after you continue.")
                                  : app.tr("Рука откроется после нажатия.", "The hand will appear after you continue.")
                            color: app.lightTheme ? "#36543d" : "#cfc5ac"
                            horizontalAlignment: Text.AlignHCenter
                            wrapMode: Text.Wrap
                            font.pixelSize: page.unit
                        }
                        Button {
                            objectName: "transferContinue"
                            anchors.horizontalCenter: parent.horizontalCenter
                            text: app.tr("Продолжить", "Continue")
                            onClicked: {
                                if (page.defenseActive && !page.defenseReady)
                                    page.defenseConfirmed = true
                                else
                                    game.acknowledgeTransfer()
                            }
                        }
                    }
                }
            }
        }
    }
}
