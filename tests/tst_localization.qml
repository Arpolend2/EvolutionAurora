import QtQuick 2.6
import QtTest 1.2
import Sailfish.Silica 1.0
import "../qml" as GameUi
import "../qml/English.js" as English

TestCase {
    name: "Localization"
    when: windowShown
    visible: true
    width: 800
    height: 800

    property var palette: QtObject { property color highlightColor: "#168032" }
    QtObject {
        id: game
        signal botAction(var action)
        property bool started: false
        property int activePlayer: 0
        property var players: []
        property string persistenceError: ""
    }

    Component {
        id: cardComponent
        GameUi.HandCard {
            width: 306
            height: 461.5
            english: true
            lightTheme: true
            interactive: false
        }
    }

    SignalSpy {
        id: cardPress
        signalName: "pressedAt"
    }

    Component {
        id: rulesComponent
        GameUi.RulesPage {
            english: true
        }
    }

    function test_traitsAndRules() {
        compare(Object.keys(English.traits).length, 19)
        compare(English.rules.length, 28)
        for (var trait in English.traits) {
            verify(English.traits[trait][0].length > 0)
            verify(English.traits[trait][1].length > 0)
            verify(!/[А-Яа-яЁё]/.test(English.traits[trait].join(" ")))
        }
        for (var i = 0; i < English.rules.length; ++i) {
            verify(!!(English.rules[i].header || English.rules[i].title))
            verify(!/[А-Яа-яЁё]/.test(JSON.stringify(English.rules[i])))
        }
        compare(English.player("Игрок 2"), "Player 2")
        compare(English.message("Сначала накормите симбионта."), "Feed the symbiont first.")
        compare(English.message("Животное 7 использовало пиратство."), "Animal 7 used piracy.")
    }

    function test_cardLanguageAndTheme() {
        var card = createTemporaryObject(cardComponent, this, {
            card: {trait: "Большой", secondaryTrait: "Хищник"}
        })
        verify(card !== null)
        compare(card.layer.enabled, true)
        compare(findChild(card, "englishCardText").visible, true)
        compare(findChild(card, "englishCardTitle").text, "+1 LARGE")
        compare(findChild(card, "englishCardSecondary").text, "+1 PREDATOR")
        card.interactive = true
        cardPress.target = card
        mouseClick(card, card.width / 2, card.height / 2)
        compare(cardPress.count, 1)
        card.english = false
        card.lightTheme = false
        mouseClick(card, card.width / 2, card.height / 2)
        compare(cardPress.count, 2)
        compare(findChild(card, "englishCardText").visible, false)
        compare(card.layer.enabled, false)
    }

    function test_rulesOrientations() {
        var page = createTemporaryObject(rulesComponent, this, {width: 700, height: 400})
        verify(page !== null)
        compare(page.landscape, true)
        compare(findChild(page, "rulesHeader0").text, "Objective")
        compare(findChild(page, "rulesTitle9").text, "Predator")
        verify(findChild(page, "rulesText27").text.indexOf("symbiont") >= 0)
        wait(100)
        for (var i = 0; i < English.rules.length; ++i) {
            var entry = findChild(page, "rulesEntry" + i)
            verify(entry !== null)
            verify(entry.width <= page.width)
            verify(entry.height > 0, "Empty rules entry " + i)
        }
        page.width = 400
        page.height = 700
        wait(100)
        compare(page.landscape, false)
        compare(findChild(page, "rulesHeader0").text, "Objective")
        for (i = 0; i < English.rules.length; ++i) {
            entry = findChild(page, "rulesEntry" + i)
            verify(entry.width <= page.width)
            verify(entry.height > 0, "Empty rules entry " + i)
        }
        page.english = false
        compare(findChild(page, "rulesHeader0").text, "Цель игры")
    }

    function test_setupLanguageAndTheme() {
        var component = Qt.createComponent("../qml/evolution.qml")
        verify(component.status === Component.Ready, component.errorString())
        var app = createTemporaryObject(component, this, {width: 700, height: 400, english: true})
        verify(app !== null)
        compare(findChild(app, "setupTitle").title, "Evolution")
        compare(findChild(app, "setupPlayerCount").label, "Players")
        Theme.colorScheme = Theme.DarkOnLight
        compare(app.lightTheme, true)
        Theme.colorScheme = Theme.LightOnDark
        compare(app.lightTheme, false)
        app.width = 400
        app.height = 700
        app.english = false
        compare(findChild(app, "setupTitle").title, "Эволюция")
        compare(findChild(app, "setupPlayerCount").label, "Игроков")
    }
}
