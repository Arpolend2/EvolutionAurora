import QtQuick 2.6
import QtTest 1.2
import "../qml" as GameUi

TestCase {
    name: "AnimalCard"
    when: windowShown
    width: 500
    height: 500

    Component {
        id: cardComponent
        GameUi.AnimalCard {
            width: 120
            height: 300
        }
    }

    function test_food_distribution() {
        var animal = {
            id: 1, food: 4, lightFood: 2,
            traits: [
                {trait: "Большой", secondaryTrait: "Хищник", propertyIndex: 0},
                {trait: "Паразит", secondaryTrait: "Хищник", propertyIndex: 0},
                {trait: "Спячка", secondaryTrait: "Хищник", propertyIndex: 1}
            ]
        }
        var card = createTemporaryObject(cardComponent, this, {animal: animal})
        verify(card !== null)
        var large = findChild(card, "playedTrait0")
        var parasite = findChild(card, "playedTrait1")
        var predator = findChild(card, "playedTrait2")
        compare(large.foodCount, 1)
        compare(large.lightFoodCount, 1)
        compare(parasite.foodCount, 2)
        compare(parasite.lightFoodCount, 0)
        compare(predator.foodCount, 0)
        animal.food = 5
        card.animal = animal
        compare(predator.foodCount, 1)
        compare(predator.lightFoodCount, 0)
        animal.food = 1
        animal.lightFood = 0
        card.animal = animal
        compare(large.foodCount, 0)
        compare(parasite.foodCount, 0)
        compare(predator.foodCount, 0)
    }

    function test_hibernation_rotation() {
        var animal = {
            id: 1, food: 0, lightFood: 0, sleeping: false,
            traits: [{trait: "Спячка", secondaryTrait: "Хищник", propertyIndex: 0}]
        }
        var card = createTemporaryObject(cardComponent, this, {animal: animal})
        verify(card !== null)
        var trait = findChild(card, "playedTrait0")
        compare(trait.rotation, 0)
        var oldX = trait.x
        var oldY = trait.y
        var oldZ = trait.z
        animal.sleeping = true
        card.animal = animal
        compare(trait.rotation, 90)
        compare(trait.x, oldX)
        compare(trait.y, oldY)
        compare(trait.z, oldZ)
        verify(trait.z < 0)
        animal.sleeping = false
        card.animal = animal
        compare(trait.rotation, 0)
    }
}
