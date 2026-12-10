import QtQuick 2.6
import QtTest 1.2
import "../qml" as GameUi

TestCase {
    id: test
    name: "TraitAnimation"
    when: windowShown
    visible: true
    width: 500
    height: 500

    Component {
        id: handCard
        GameUi.HandCard {
            width: 244
            height: 368
            card: ({trait: "Большой", secondaryTrait: "Хищник"})
        }
    }

    Component {
        id: traitAnimation
        GameUi.TraitAnimation { width: 250; height: 129 }
    }

    function test_plays_only_the_selected_property_data() {
        return [{tag: "primary", propertyIndex: 0}, {tag: "secondary", propertyIndex: 1}]
    }

    function test_plays_only_the_selected_property(data) {
        var card = createTemporaryObject(handCard, test, {selectedProperty: data.propertyIndex})
        tryCompare(findChild(card, "cardArtwork"), "status", Image.Ready)
        waitForRendering(card)
        var original = grabImage(card)
        var primary = findChild(findChild(card, "cardTraitAnimation"), "traitSprite")
        var secondary = findChild(findChild(card, "cardSecondaryAnimation"), "traitSprite")
        var sprite = data.propertyIndex ? secondary : primary
        sprite.paused = true
        card.animateIllustration = true
        compare(primary.running, data.propertyIndex === 0)
        compare(secondary.running, data.propertyIndex === 1)
        sprite.currentFrame = 8
        tryVerify(function() { return !grabImage(card).equals(original) })
        card.animateIllustration = false
        compare(sprite.running, false)
        compare(sprite.visible, false)
    }

    function test_running_uses_last_atlas_row_and_loops() {
        var art = createTemporaryObject(traitAnimation, test, {name: "running"})
        var sprite = findChild(art, "traitSprite")
        compare(sprite.frameCount, 96)
        compare(sprite.frameDuration, 90)
        tryVerify(function() { return sprite.currentFrame >= 94 }, 12000)
        tryVerify(function() { return sprite.currentFrame < 8 }, 1000)
    }

    function test_original_card_at_the_loop_boundary_data() {
        return [{tag: "swimming", trait: "Водоплавающее", secondary: ""},
                {tag: "cooperation", trait: "Сотрудничество", secondary: "Жировой запас"}]
    }

    function test_original_card_at_the_loop_boundary(data) {
        var card = createTemporaryObject(handCard, test, {
            card: {trait: data.trait, secondaryTrait: data.secondary}
        })
        tryCompare(findChild(card, "cardArtwork"), "status", Image.Ready)
        verify(waitForRendering(card))
        var original = grabImage(card)
        var sprite = findChild(findChild(card, "cardTraitAnimation"), "traitSprite")
        sprite.paused = true
        card.animateIllustration = true
        compare(sprite.frameCount, 16)
        compare(sprite.frameDuration, 280)
        compare(sprite.currentFrame, 0)
        tryVerify(function() { return grabImage(card).equals(original) })
        sprite.currentFrame = 15
        tryVerify(function() { return !grabImage(card).equals(original) })
        sprite.paused = false
        tryCompare(sprite, "currentFrame", 0, 1000)
        tryVerify(function() { return grabImage(card).equals(original) })
    }

    function test_static_start_frames_match_card_art_data() {
        return [{tag: "mimicry", name: "mimicry"},
                {tag: "scavenger", name: "scavenger"},
                {tag: "symbiosis", name: "symbiosis"},
                {tag: "piracy", name: "piracy"},
                {tag: "tail-loss", name: "tail-loss"},
                {tag: "communication", name: "communication"},
                {tag: "grazing", name: "grazing"},
                {tag: "hibernation", name: "hibernation"},
                {tag: "poisonous", name: "poisonous"},
                {tag: "camouflage", name: "camouflage"},
                {tag: "sharp-vision", name: "sharp-vision"},
                {tag: "predator", name: "predator"}]
    }

    function test_static_start_frames_match_card_art(data) {
        var art = createTemporaryObject(traitAnimation, test, {name: data.name})
        var sprite = findChild(art, "traitSprite")
        sprite.paused = true
        compare(sprite.currentFrame, 0)
        verify(art.originalCardFrame)
        sprite.currentFrame = 1
        verify(!art.originalCardFrame)
    }

    function test_burrowing_starts_hidden() {
        var art = createTemporaryObject(traitAnimation, test, {name: "burrowing"})
        var sprite = findChild(art, "traitSprite")
        sprite.paused = true
        compare(sprite.currentFrame, 0)
        verify(!art.originalCardFrame)
    }

    function test_large_returns_to_the_original_card() {
        var card = createTemporaryObject(handCard, test)
        tryCompare(findChild(card, "cardArtwork"), "status", Image.Ready)
        verify(waitForRendering(card))
        var original = grabImage(card)
        var sprite = findChild(findChild(card, "cardTraitAnimation"), "traitSprite")
        sprite.paused = true
        card.animateIllustration = true
        compare(sprite.frameCount, 16)
        compare(sprite.frameDuration, 280)
        tryVerify(function() { return grabImage(card).equals(original) })
        sprite.currentFrame = 5
        tryVerify(function() { return !grabImage(card).equals(original) })
        sprite.currentFrame = 15
        tryVerify(function() { return grabImage(card).equals(original) })
    }

    function test_fat_returns_to_its_starting_pose() {
        var art = createTemporaryObject(traitAnimation, test, {name: "fat"})
        var sprite = findChild(art, "traitSprite")
        verify(!art.originalCardFrame)
        tryVerify(function() { return sprite.currentFrame >= 14 }, 6000)
        tryVerify(function() { return sprite.currentFrame < 4 }, 1000)
    }
}
