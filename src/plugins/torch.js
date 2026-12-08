// Torch and Frost: a tool that heats whatever the cursor is held over, and
// one that cools it.
//
// Neither puts anything down or blows anything about: they only move the
// temperature of the cells under them, the air included, by a steady amount
// every frame they are held, so what happens next is up to the materials.
// Under the torch, water boils after a couple of frames, wood catches after
// a few more, Glauber's salt falls to powder almost at once, and a rock
// heated for a while stays hot and warms whatever is laid against it after
// the torch has gone. Under the frost, steam condenses and rains, a hot
// rock is quenched without any water, lava sets to stone, and a flame or a
// pool of burning oil goes out. The heat or the cold left in a solid drains
// away over the next half minute or so, however deep it went, and the air
// itself drifts back to the world's own temperature sooner than that.
//
// The circle is the size set in the panel, like the brush, and never
// smaller than a few cells, since the push fades towards the rim and a
// single cell's worth would not boil anything. `sandy.heat` adds degrees at
// the centre, and a negative number takes them away.

const radius = (t) => Math.max(t.radius, 4);

sandy.tool({
    name: "Torch",
    onDrag: (t) => {
        sandy.heat(t.x, t.y, radius(t), 60);
    },
});

sandy.tool({
    name: "Frost",
    onDrag: (t) => {
        sandy.heat(t.x, t.y, radius(t), -60);
    },
});
