import QtQuick 2.6
import QtTest 1.2
import Sailfish.Silica 1.0

TestCase {
    id: test
    name: "DefenseOnBoard"
    when: windowShown
    visible: true
    width: 1200
    height: 700

    QtObject {
        id: game
        signal botAction(var action)
        property bool started: true
        property int playerCount: 2
        property int activePlayer: 0
        property int foodSupply: 4
        property bool activePlayerHungry: true
        property bool feedingActionDone: false
        property bool gameFinished: false
        property string persistenceError: ""
        property var defense: ({})
        property int round: 1
        property int cardsRemaining: 42
        property string phase: "feeding"
        property string phaseTitle: "Питание"
        property string status: ""
        property string foodRoll: ""
        property var hand: []
        property var players: []
        property string lastAction: ""
        property int lastChoice: -1
        property int fastResult: 3
        property bool transferOnFast: false
        property int transfersAcknowledged: 0
        function acknowledgeTransfer() {
            ++transfersAcknowledged
            phase = "feeding"
        }
        function rollFastDefense() {
            resolveDefense("fast", -1)
            if (transferOnFast) {
                activePlayer = 1
                phase = "transfer"
            }
            return fastResult
        }
        function resolveDefense(action, choice) {
            lastAction = action
            lastChoice = choice
            if (action === "fast") {
                var next = defense
                if (fastResult >= 4 || (next.alternatives.length === 0 && next.cards.length === 0))
                    defense = {}
                else
                    defense = {attacker: next.attacker, target: next.target, owner: next.owner, ownerIndex: next.ownerIndex,
                               fast: false, alternatives: next.alternatives, cards: next.cards}
            } else {
                defense = {}
            }
            return true
        }
    }

    property var app
    property var page
    function init() {
        game.lastAction = ""
        game.lastChoice = -1
        game.defense = {}
        game.activePlayer = 0
        game.playerCount = 2
        game.phase = "feeding"
        game.transferOnFast = false
        game.transfersAcknowledged = 0
        game.foodSupply = 4
        game.players = [
            {index: 0, name: "Бот", bot: true, score: 0, pairs: [],
             animals: [{id: 10, food: 0, lightFood: 0, traits: []}]},
            {index: 1, name: "Игрок", bot: false, score: 0, pairs: [],
             animals: [
                 {id: 20, food: 0, lightFood: 0, traits: [
                     {id: 1, trait: "Быстрое", secondaryTrait: "", propertyIndex: 0},
                     {id: 2, trait: "Мимикрия", secondaryTrait: "", propertyIndex: 0},
                     {id: 3, trait: "Отбрасывание хвоста", secondaryTrait: "", propertyIndex: 0},
                     {id: 4, trait: "Большой", secondaryTrait: "Хищник", propertyIndex: 0},
                     {id: 5, trait: "Сотрудничество", secondaryTrait: "Хищник", propertyIndex: 0, partnerId: 21}
                 ]},
                 {id: 21, food: 0, lightFood: 0, traits: []}
             ]}
        ]
        var component = Qt.createComponent("../qml/evolution.qml")
        verify(component.status === Component.Ready, component.errorString())
        app = createTemporaryObject(component, test, {width: 1200, height: 700})
        verify(app !== null)
        wait(10)
        findChild(app, "resumeGame").clicked()
        page = findChild(app, "gamePage")
        verify(page !== null)
        wait(350)
    }

    function beginDefense(fast, alternatives, cards) {
        game.defense = {attacker: 10, target: 20, owner: "Игрок", ownerIndex: 1,
                        fast: fast, alternatives: alternatives, cards: cards}
        wait(50)
    }

    function openAnimal(id) {
        var card = findChild(app, "animalCard" + id)
        verify(card !== null)
        mouseClick(card, card.width / 2, card.height - card.cardHeight / 2)
        wait(30)
    }

    function clickTrait(index) {
        var activation = findChild(app, "detailActivation" + index)
        verify(activation && activation.enabled)
        var scroll = findChild(app, "traitDetailScroll")
        var position = activation.mapToItem(scroll.contentItem, 0, 0)
        scroll.contentY = Math.max(0, Math.min(scroll.contentHeight - scroll.height, position.y))
        wait(30)
        mouseClick(activation, activation.width / 2, activation.height / 2)
        wait(30)
    }

    function test_fast_and_tail() {
        beginDefense(true, [{id: 21}], [{id: 3}, {id: 4}, {id: 5}])
        verify(findChild(app, "animalCard10").attackerHighlighted)
        verify(findChild(findChild(app, "animalCard10"), "attackHighlight").visible)
        verify(findChild(app, "animalCard20").defenseTargetHighlighted)
        compare(findChild(app, "animalCard20").highlightedTraitIds.length, 1)
        openAnimal(20)
        verify(!findChild(app, "detailActivation1").enabled)
        clickTrait(0)
        compare(game.lastAction, "fast")
        var die = findChild(app, "defenseDie")
        verify(findChild(app, "defenseDice").visible)
        verify(page.defenseDiceActive)
        wait(1600)
        compare(die.value, game.fastResult)
        wait(1100)
        verify(!page.defenseDiceActive)
        openAnimal(20)
        clickTrait(2)
        verify(findChild(app, "detailActivation4").enabled)
        clickTrait(4)
        compare(game.lastAction, "tail")
        compare(game.lastChoice, 5)
        verify(!findChild(app, "animalCard10").attackerHighlighted)
    }

    function test_mimicry() {
        beginDefense(false, [{id: 21}], [])
        openAnimal(20)
        clickTrait(1)
        compare(page.defenseChoice, "mimic")
        verify(findChild(app, "animalCard21").defenseTargetHighlighted)
        openAnimal(10)
        compare(game.lastAction, "")
        findChild(app, "defenseCancel").clicked()
        compare(page.defenseChoice, "")
        openAnimal(20)
        clickTrait(1)
        openAnimal(21)
        compare(game.lastAction, "mimic")
        compare(game.lastChoice, 21)
    }

    function test_portrait_card_selection() {
        app.width = 500
        app.height = 900
        beginDefense(true, [], [])
        openAnimal(20)
        clickTrait(0)
        compare(game.lastAction, "fast")
        verify(findChild(app, "defenseDice").visible)
        verify(page.defenseDiceActive && !page.defensePending)
        compare(page.displayedActivePlayer, 1)
        compare(page.seatForPlayer(1).relativeSeat, 2)
        verify(findChild(app, "animalCard10").attackerHighlighted)
        wait(1600)
        compare(findChild(app, "defenseDie").value, 3)
        wait(1000)
        verify(!page.defenseDiceActive)
        compare(page.displayedActivePlayer, 1)
    }

    function test_waits_for_bot_playback() {
        app.botActionCurrent = {beforePlayers: game.players}
        beginDefense(false, [], [])
        verify(!page.defenseActive)
        compare(page.displayedActivePlayer, 1)
        verify(!findChild(app, "animalCard10").attackerHighlighted)
        app.botActionCurrent = null
        wait(30)
        verify(page.defenseActive)
        compare(page.displayedActivePlayer, 1)
        verify(findChild(app, "animalCard10").attackerHighlighted)
    }

    function test_transfer_waits_for_fast_animation() {
        var players = game.players
        players[0].bot = false
        game.players = players.slice()
        game.transferOnFast = true
        beginDefense(true, [], [])
        var overlay = findChild(app, "transferOverlay")
        verify(overlay.visible)
        findChild(app, "transferContinue").clicked()
        openAnimal(20)
        clickTrait(0)
        compare(game.phase, "transfer")
        verify(page.defenseDiceActive)
        verify(!overlay.visible)
        compare(page.seatForPlayer(1).relativeSeat, 2)
        wait(1600)
        compare(findChild(app, "defenseDie").value, game.fastResult)
        verify(page.defenseDiceActive)
        verify(!overlay.visible)
        wait(1000)
        verify(!page.defenseDiceActive)
        verify(overlay.visible)
    }

    function test_defense_notice_orientations() {
        beginDefense(false, [], [{id: 3}])
        compare(page.seatForPlayer(1).relativeSeat, 2)
        compare(page.seatForPlayer(0).relativeSeat, 0)
        verify(findChild(app, "defenseNotice").visible)
        verify(findChild(app, "defenseAccept") === null)
        verify(findChild(app, "defenseOverlay") === null)
        var area = findChild(app, "handArea")
        var notice = findChild(app, "defenseNotice")
        verify(notice.width <= area.width)
        app.width = 500
        app.height = 900
        wait(50)
        verify(notice.width <= area.width)
        compare(page.seatForPlayer(1).relativeSeat, 2)
    }

    function test_defender_seat_in_four_player_game() {
        var players = game.players.slice()
        players.push({index: 2, name: "Третий", bot: true, score: 0, pairs: [], animals: []})
        players.push({index: 3, name: "Четвёртый", bot: true, score: 0, pairs: [], animals: []})
        game.playerCount = 4
        game.players = players
        beginDefense(false, [], [{id: 3}])
        compare(page.seatForPlayer(1).relativeSeat, 2)
        compare(page.seatForPlayer(2).relativeSeat, 3)
        compare(page.seatForPlayer(3).relativeSeat, 0)
        compare(page.seatForPlayer(0).relativeSeat, 1)
        game.defense = {}
        wait(30)
        compare(page.seatForPlayer(1).relativeSeat, 2)
        game.activePlayer = 2
        compare(page.seatForPlayer(1).relativeSeat, 2)
        players[2].bot = false
        game.players = players.slice()
        compare(page.seatForPlayer(2).relativeSeat, 2)
        game.activePlayer = 3
        compare(page.seatForPlayer(2).relativeSeat, 2)
        beginDefense(false, [], [{id: 3}])
        compare(page.seatForPlayer(1).relativeSeat, 2)
        game.defense = {}
        compare(page.seatForPlayer(1).relativeSeat, 2)
        game.activePlayer = 2
        compare(page.seatForPlayer(2).relativeSeat, 2)
    }

    function test_food_scroll_orientations() {
        game.foodSupply = 240
        var view = findChild(app, "handView")
        var grid = findChild(app, "foodTokens")
        var firstToken = findChild(app, "foodToken0")
        var secondToken = findChild(app, "foodToken1")
        var lastToken = findChild(app, "foodToken239")
        verify(view && grid && firstToken && secondToken && lastToken)
        for (var orientation = 0; orientation < 2; ++orientation) {
            app.width = orientation === 0 ? 1200 : 500
            app.height = orientation === 0 ? 700 : 900
            wait(50)
            compare(view.flickableDirection, Flickable.VerticalFlick)
            compare(view.contentWidth, view.width)
            verify(grid.width <= view.width)
            verify(view.contentHeight > view.height)
            if (orientation === 0) {
                compare(firstToken.x, secondToken.x)
                verify(secondToken.y < firstToken.y)
                compare(firstToken.y + firstToken.height, grid.height)
                compare(view.contentY, view.contentHeight - view.height)
            } else {
                compare(firstToken.y, secondToken.y)
                verify(secondToken.x > firstToken.x)
            }
            view.contentY = orientation === 0 ? 0 : view.contentHeight - view.height
            wait(30)
            var lastPosition = lastToken.mapToItem(view, 0, 0)
            verify(lastPosition.x >= 0 && lastPosition.x + lastToken.width <= view.width)
            verify(lastPosition.y >= 0 && lastPosition.y + lastToken.height <= view.height)
        }
    }

    function test_few_food_tokens_start_at_bottom() {
        var view = findChild(app, "handView")
        var firstToken = findChild(app, "foodToken0")
        var secondToken = findChild(app, "foodToken1")
        verify(view && firstToken && secondToken)
        wait(50)
        var firstPosition = firstToken.mapToItem(view, 0, 0)
        var secondPosition = secondToken.mapToItem(view, 0, 0)
        verify(Math.abs(firstPosition.y + firstToken.height - view.height) < 1)
        compare(firstPosition.x, secondPosition.x)
        verify(secondPosition.y < firstPosition.y)
    }

    function test_multiple_humans_confirm_handoff() {
        var players = game.players
        players[0].bot = false
        game.players = players.slice()
        beginDefense(false, [], [{id: 3}])
        var overlay = findChild(app, "transferOverlay")
        var title = findChild(app, "transferTitle")
        verify(overlay.visible)
        compare(title.text, "Передайте устройство\nИгрок")
        verify(!findChild(app, "defenseNotice").visible)
        openAnimal(20)
        compare(page.inspectedAnimal, null)
        findChild(app, "transferContinue").clicked()
        verify(!overlay.visible)
        verify(findChild(app, "defenseNotice").visible)
        openAnimal(20)
        verify(page.inspectedAnimal !== null)
        page.inspectedAnimal = null
        game.defense = {}
        game.activePlayer = 1
        game.phase = "transfer"
        verify(overlay.visible)
        compare(title.text, "Передайте устройство\nИгрок")
        findChild(app, "transferContinue").clicked()
        compare(game.transfersAcknowledged, 1)
        verify(!overlay.visible)
    }
}
