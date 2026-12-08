# Sandy 3

A **falling-sand** world written in Rust, where the physics runs on the GPU.

It runs natively on Windows, macOS and Linux, and on a phone, Android or
iOS, with a smaller world (see [On a phone](#on-a-phone)). Plugins are
JavaScript files: drop one on the window to add a material, a tool or a
world. A JavaScript file can also drive the whole game, in the window or with
no window at all, which is how it is tested and how anything else that wants
to run it by remote does so (see [Scripting](#scripting)).

It is a companion to [Sandy 2](https://github.com/playforge-coding/sandy-2),
which does the same job with a cellular automaton on the CPU. The difference is
where the tick happens. Here the grid lives in a GPU buffer from the moment it
is created, every tick is a handful of compute dispatches over it, and the
renderer reads that same buffer. Nothing is ever copied back to main memory.

The kernels are written as ordinary Rust functions with
[CubeCL](https://github.com/tracel-ai/cubecl), which type checks them with the
rest of the crate and compiles them, when the game starts, for whatever it is
running on: Metal's shading language on a Mac, WGSL elsewhere, and CUDA, ROCm
or plain CPU code on a build that asks for those (see
[What it computes on](#what-it-computes-on)). The drawing is hand-written WGSL,
put on the card by [`wgpu`](https://docs.rs/wgpu).

## Materials

Painted from the on-screen picker, or with the number keys:

| Material | Behaves like | Notes |
|----------|--------------|-------|
| **Sand** | powder, falls and piles | leans in a breeze; a gust lifts it off the ground and carries it |
| **Stone** | solid, immovable | |
| **Water** | liquid, runny | finds its level fast; boils to steam at 100°C, on fire or lava or under the torch, quenching the lava to black sand; spits into steam with sulfuric acid, and thins hydrochloric acid out into more of itself; soaks up hydrogen chloride and turns to hydrochloric acid; dissolves salt into salt water; freezes to ice below 0°C; takes up sulfur dioxide and turns to sulfurous acid |
| **Lava** | liquid, very thick | heaps into a mound and oozes rather than runs; glows; a source of heat at 1100°C that warms the rock around it; sets to stone where something cools it below 700°C, as the Frost tool does; quenched to black sand by water or hydrochloric acid, which skins a pool over and sinks under a flow that reaches the sea; crusts over to stone under sulfuric acid |
| **Soil** | solid, immovable | terrain; a hillside of it holds its shape |
| **Hydrochloric Acid** | liquid, runny | a little thicker than water and heavier, so it sinks to the bottom of a pond, thinning into it as it goes; eats through stone and soil fast, fizzing as it does; boils off on lava or fire, quenching the lava as water does, and puts fire out; leaves wood alone; gives up its gas where it touches sulfuric acid |
| **Sulfuric Acid** | liquid, thick | oily, slow to level, and heavy enough to sink under water and hydrochloric acid; spits into steam with water; pulls hydrogen chloride gas out of hydrochloric acid and out of salt; eats stone and soil slowly; chars wood and leaves, soaking on in through the char so a pool blackens much deeper than a splash; fumes away on lava or fire only slowly, and crusts lava over to stone |
| **Fire** | gas, rises | flickers out in about half a second; a source of heat at 800°C; goes out if it is cooled below 250°C, as under the Frost tool; boils water; heats the air above it; burns yellow next to salt |
| **Steam** | gas, rises | boiled off water or either acid by fire or lava, and given off by the acids as they work; heats the air above it and mists it white; thins away, or condenses on a ceiling, or under the Frost tool, and rains |
| **Wood** | solid, immovable | a tree trunk; catches from fire or lava, slowly, or on its own above 300°C; a poor conductor of heat; sulfuric acid chars it |
| **Leaves** | solid, immovable | a tree's canopy; catches in a moment, or on its own above 250°C; sulfuric acid chars it |
| **Smoke** | gas, rises | given off by wood and leaves as they burn, but not by fire alone; rises slower than steam and lasts longer; stains the air it passes through |
| **Black Sand** | powder, falls and piles | the glassy grit lava shatters into where water quenches it; as heavy as sand |
| **Char** | solid, immovable | what sulfuric acid leaves of wood and leaves, standing where they stood; acid lying on it soaks in; burns, slower than wood and with no smoke |
| **Hydrogen Chloride** | gas, sinks slowly | given off where the two acids meet, bubbling up out of the hydrochloric acid, and where lava runs into salt water; heavier than air, so it settles like a fog, drifts on the breeze, then creeps along the ground and pools in hollows; stains the air a pale mist; dissolves into water, turning it to acid |
| **Salt** | powder, falls and piles | white, a little lighter than sand, and blown about like it; dissolves in water; gives off hydrogen chloride under sulfuric acid, which leaves sodium sulfate behind; turns a flame yellow and slowly goes up in it; melts ice and snow into salt water at -21°C; melts into glass with sand |
| **Salt Water** | liquid, runny | what water becomes with salt in it; heavier than fresh water, so it sinks under it in a layer; boils off on fire or lava like water, leaving a crust of salt; lava running into it gives off a little hydrogen chloride with the steam, as it does in real life; the Ocean is made of it; freezes only below -21°C |
| **Sodium Sulfate** | powder, falls and piles | chalky white; what sulfuric acid leaves of salt; dissolves in water into sulfate water; a grain of it in sulfate water starts a crystal; turns a flame yellow |
| **Sulfate Water** | liquid, runny | heavier than salt water, so it lies under it; grows Glauber's salt off any grain of sodium sulfate in it, and slowly crusts over where it is open to the air; otherwise water, boiling off to leave sodium sulfate |
| **Glauber's Salt** | solid, immovable | clear, glassy crystals that grow up out of sulfate water in needles, now and then branching into a sheaf; above 32°C the water comes out of them and they fall back to powder |
| **Ice** | solid, immovable | water frozen below 0°C; melts back slowly, from the outside in, holding at 0°C while it does; salt melts it into salt water far colder than the ice was |
| **Snow** | powder, falls and piles | light enough to float on water, and blown about; melts from the top of a drift down; a deep drift slowly packs into ice |
| **Dry Ice** | powder, falls and piles | frozen carbon dioxide, held at -78°C, so it chills whatever is against it and freezes water around it; boils off into the gas, slowly in air, faster in water, and in a rush against a flame or under the torch |
| **Carbon Dioxide** | gas, sinks slowly | heavier than air, so it settles and pools like hydrogen chloride; shows as a white mist; puts out any flame it touches |
| **Oil** | liquid, runny | floats on water; catches from a flame or on its own at 260°C and burns across the surface with black smoke, eating down into the pool; water poured on sinks through it, and the last film on a pond is left unburnt; carbon dioxide smothers it, and the Frost tool cools it until it goes out |
| **Sulfur** | powder, falls and piles | yellow; melts at 115°C; catches from a flame or on its own at 232°C and burns as a red pool under a blue flame, giving off sulfur dioxide; water, carbon dioxide or the Frost tool puts it out |
| **Molten Sulfur** | liquid, runny | orange; sets back into powder as it cools under 110°C; burns as the powder does |
| **Sulfur Dioxide** | gas, sinks slowly | what burning sulfur gives off; about twice as heavy as air, so it pools on the ground; stains the air a faint yellow; dissolves into water as sulfurous acid |
| **Sulfurous Acid** | liquid, runny | a weak acid, what water becomes with sulfur dioxide in it; eats stone and soil slowly; gives its gas back up when it boils |
| **Molten Glass** | liquid, thicker than lava | what sand melts into, at 900°C with salt or sodium sulfate in it, or 1700°C on its own; glows; sets into glass below 600°C |
| **Glass** | solid, immovable | pale and clear; melts again above 900°C |

The last twenty-six come from the built-in plugins (see [Plugins](#plugins)), and
that is the order the picker lists them in after the five above.

Fire and steam are ordinary tiles that rise instead of fall, being lighter
than the air. What sets them apart is that they warm it: a cell of either
pushes the air it sits in upwards every tick, so a plume of steam off a
boiling pool, or a bonfire, stands in its own updraft, which the haze shows
and which lifts loose sand it passes over. Wood and leaves are the fuel: a
cell of either next to fire becomes fire, so a flame held to a tree runs up
through the canopy and works its way down the trunk, and the fire it makes
burns out as it reaches the open air. Some of what burns goes up as smoke
instead. Smoke stains the air it sits in, and the stain drifts off on the
wind, so a burning tree hangs in a grey haze and a gust carries it away.

Salt in a fire turns the flame the deep yellow of a sodium street lamp. That
yellow flame is a material of its own that only salt makes, so it is not in
the picker, but it is fire in everything else: it lights wood and boils water
just the same.

Glauber's salt grows. Drop a pinch of sodium sulfate into sulfate water and
the grains settle on the bottom, and from each a needle of crystal climbs up
through the water, thickening a little as it goes and now and then putting
out another beside it. Only the tip grows quickly: that is a material of its
own, kept out of the picker, which the water above it joins and which leaves
plain crystal behind as it climbs. In real life the crystals are mostly grown
by cooling a hot solution, and melt again at 32°C. Here they grow from a
grain or a dried crust, and come apart at that temperature: hold the torch
near them, or grow them in the desert, and they fall back to powder.

Hydrogen chloride, carbon dioxide and sulfur dioxide are the gases that
sink. They are heavier than the air, but only a little, so rather than
falling like sand they settle slowly, riding any breeze on the way down, and
once they are down they spread out along the ground and fill whatever low
places they find. A cloud of carbon dioxide rolling into a hollow puts out
whatever is burning there.

Oil and sulfur burn differently from wood. A flame is a gas, so one made in
a pool of liquid floats straight off it and leaves nothing hot behind. So
each has a burning form of its own, kept out of the picker, that stays in
the pool, holds itself hot, and gives off flames from the top until it is
used up. It only burns where it is open to the air, so a fire runs across
the surface and eats down from there, and burning oil or sulfur that is
covered over goes out. Oil next to the flames warms and gives off vapour
first, which is another hidden form, and only that catches. Sulfur's flame
is a dim blue, and what it leaves in the air is sulfur dioxide, which a pond
takes up as acid.

## Temperature

Every cell has a temperature, and it travels with the cell: a hot grain
stays hot as it falls. Each tick a cell trades some heat with the four cells
around it, faster between good conductors, so a pond warms through evenly
and a wall of rock gets hot through slowly, and a wood beam hardly at all.
What one cell gains the other loses, so the trade itself keeps heat, and it
is made and shed elsewhere. Lava and fire hold to their own temperatures,
eleven hundred degrees and eight hundred, and warm whatever they touch for
as long as they are there. The air drifts back to the world's own
temperature a little every tick, so a flame warms the air for a cell or two
around it and no further, and heat does not pile up in the sky. Everything
else, sand, stone, water, takes whatever heat it is given and then loses it
again slowly, wherever it lies: half of it in about twelve seconds. So a
rock under the torch glows for a while and is cold again inside a minute,
however deep in the ground it is, and the rock round a lava pool is hot for
twenty cells or so and no further however long the pool sits there. Cold
goes the same way.

Lava and fire hold firmly but are not pinned, so something cold enough takes
heat out of them faster than they put it back. A lava pool left alone stays
molten for good, even in a world a hundred below. Under the Frost tool it
drops below 700 degrees and sets to stone where it lies, crusting over from
wherever the cold is; the stone is hot at first and cools like any other.
The thin edge of a splash on cold rock sets the same way. A
flame cooled below 250 goes out, and so do burning oil and burning sulfur
once they are cooled under where they catch, which is how Frost puts a fire
out.

Materials act on it. Water boils at a hundred degrees however it got there,
so a pond over a lava pool boils from the bottom and a kettle of it heats
through from a hot stone beside it. Wood catches at about three hundred
degrees and leaves a little sooner, which is how a fire jumps a gap to the
next branch through the hot air between. Glauber's salt melts at thirty-two.
Steam holds itself at a hundred and never cools far on its own, but chilled
well below that, which the Frost tool does, it condenses and rains out.
Water freezes below nought, so the Frost tool skins a pond over from the top,
and salt water only below -21. Sulfur melts at 115 and catches at 232, oil
catches at 260, and sand melts into glass at 900 with salt or sodium sulfate
in it and 1700 without, which only the torch reaches.
The old contact rules are still there, so a flame against water boils it
the instant it touches, as it always did; the heat does the same job a
tick later, and reaches where a touch cannot.

Each world has a climate: the forest is at twenty degrees, the plains a
little warmer, the ocean cool, the caverns cooler, and the desert hot enough
that Glauber's salt will not keep there. The Temperature slider under the
World buttons shows it and changes it, from a hundred below to two hundred
above: the air follows in a few seconds and the ground and the water in a
minute or so, so a pond freezes over at ten below and boils dry at a
hundred and fifty. Building a world puts the slider back at that world's
own climate. The panel's View section has a
Show heat box, also on the **H** key, which colours the whole world by
temperature instead, from a night blue through the blue of room temperature,
green for hot water, yellow for kindling and red for flame, out to white at
lava. It is the way to see what a torch or a lava pool is doing to the rock
around it.

Hot things do not yet rise because they are hot: fire and steam push the air
up by a number of their own, as they did before, rather than by their
temperature, and heat in the air does not blow along with the wind. Nothing
has a heat capacity either, so a drop of water warms as fast as a grain of
sand. Those can follow.

There is no latent heat either, the heat it takes to melt something without
warming it, which is what keeps an ice cube at nought in a warm drink until
it is gone. Ice and snow fake it. Warmed past nought, each turns into a
thawing form of itself that looks the same, kept out of the picker, which
pulls itself back to nought every tick, soaking up the heat that comes in,
and only melts now and then while it is being pushed above that, and only
where it is open to the air or wet. So a block of ice melts from the outside
in over twenty seconds or so in warm air, and in a moment against lava. Dry
ice is held at -78 the same way lava is held at 1100, only less firmly, so
enough heat pushes it past and it boils off. The cold of salt melting ice is
faked too: the salt water it makes comes away at -21, the coldest salt water
can be, which is the freezing mixture an ice cream maker uses.

## Brushes and tools

A brush paints the chosen material, and which brush decides how, so a material
and a brush are picked together. A tool does something else with the cursor
and is picked instead of them. The wind tool is part of the game itself; every
brush, the plain one included, and every other tool is a plugin (see
[Plugins](#plugins)), and these are the ones built in:

| Brush | What it does |
|-------|--------------|
| **Disk** | a solid circle, the plain brush |
| **Spray** | a sprinkle of single grains inside the circle |

| Tool | What it does |
|------|--------------|
| **Wind** | sweep the cursor to blow a gust that way |
| **Fan** | blow a steady updraft where the cursor is held |
| **Torch** | heat whatever the cursor is held over, air included, sixty degrees a frame |
| **Frost** | the same, the other way: cool it sixty degrees a frame, which freezes water, sets lava to stone and puts a fire out |
| **Meteor** | click, and a ball of molten rock comes in from the top of the world and goes off where it lands |
| **Tsunami** | click, and a wave of sea rolls in from the far side of the world towards the spot |
| **Gamma Ray** | click, and a beam from the sky takes out everything in that column, down to the floor |

Painting **Eraser** is painting air, with whichever brush is picked.

### Disasters

The last three tools are set off with one click and then run by themselves.
They are the ones Sandy 2 had, and have the keys they had there: **M**,
**T** and **Y**. Pausing the world holds them where they are, and clearing
it or building a new one calls off whatever is on its way.

A **meteor** is launched from the top row, off to whichever side has room,
and flies an arc that ends on the click, trailing fire. It goes off against
the first thing in its way, whether that is the ground, a tree or a grain of
sand in the air: a heart of lava that takes the place of whatever was there,
a ball of fire round it, and a blast of wind that throws the fire outwards.
What is left is a molten crater and whatever the fire caught.

A **tsunami** breaks from the edge of the world opposite the click and
rolls towards it, building and quickening as it comes. How high above the
ground the click is sets how deep the wave is, so a click on the ground
sends a swell and one up in the sky a wall. It floods what is below its
waterline, tears out the trees in its way, and climbs over a rise it is
deep enough to cover. Land that stands higher than that turns it back,
shallower for the blow, and so does the edge of the world, so the far side
of a hill it could not cross stays dry. The wave is a crest with a long
back, and the water above its wake goes out again behind it, so what it
leaves is a flood about a third as deep as the wave was, in salt water.
There is one wave at a time; another click starts a new one.

A **gamma ray** comes straight down on the column that was clicked and
leaves a shaft of empty air as wide as itself from the sky to the floor,
through stone as easily as through sand. The front of it is fire, which
lights whatever will burn in the walls, and it leaves a scar of lava on the
floor of the world. After that the walls do what they will: sand pours in
and a lake it went through drains away.

All three are sized to the world, so they are the same fraction of a
phone's small grid as of the desktop's.

The wind is a fluid, much as it is in sandspiel. A gust blows on after the
sweep that made it, curls into eddies, goes up and over a heap and round a wall,
and strips loose sand off whatever it blows across and carries it until it dies
down. Moving air shows as a pale haze against the sky, so a sweep can be seen
even over empty ground. The gust is three times the brush size, and at least
a hundredth of the world across, thirty cells on a desktop, because a small
one fades before it has moved anything.

There is also a gentle prevailing breeze that swings on its own, enough to lean
a falling stream of sand without disturbing anything that has settled.

## Worlds

The game opens on a landscape rather than a blank grid, built from a seed
rolled at startup, so it is a different one each time. The panel's World
section picks which kind, the seed box says which one of that kind, and
Generate builds it; Random rolls a new seed and builds that. The same seed
always gives the same world, so one worth keeping can be typed back in.
Picking another kind builds it there and then. The Temperature slider below
the buttons sets how warm the world is (see [Temperature](#temperature)).

| World | What it is |
|-------|------------|
| **Forest** | gently rolling hills of soil over stone, water pooled in the valleys, and trees |
| **Plains** | near-flat grassland, dry, with the odd tree |
| **Ocean** | a deep salt-water sea over a gently rolling bed of sand |
| **Desert** | dunes of sand over stone, bone dry |
| **Caverns** | solid rock riddled with hollows, water in the deeper ones and lava in the deepest |

Every one of them is a plugin (see [Plugins](#plugins)): a JavaScript function that
is handed a blank canvas the size of the grid and paints the landscape into
it, with noise from [FastNoise2](https://github.com/Auburn/FastNoise2) for
the shape of the land. The first four share one generator and differ only in
its knobs; the caverns use a whole sheet of noise rather than a line of it.
Generation only places cells. The tick loop takes over from there, so the
water finds its level and a stream of sand pours off a ledge the moment the
world appears.

## Controls

| Input | Action |
|-------|--------|
| Hold **left mouse** | use the current tool |
| **Mouse wheel**, or a trackpad **pinch** | zoom in and out, about the cursor |
| Drag with the **right** or **middle** button, or a two-finger **trackpad scroll** | look around while zoomed in |
| **Z** / **X** | zoom in / out, about the cursor |
| **F** | fit the whole world in the window again |
| **Arrow keys** | look around, for as long as they are held |
| **1**–**9** | a material, in picker order: Sand, Stone, Water, Lava, Soil, then the plugin ones |
| **0** / **Backspace** | eraser |
| **W** | wind tool |
| **M** / **T** / **Y** | meteor, tsunami and gamma ray tools: click to set one off |
| **[** / **]** | shrink / grow the brush |
| **Space** | pause / resume |
| **.** | step one tick |
| **-** / **=** | halve / double the speed |
| **C** | clear the world |
| **G** | build the world again from the seed in the box |
| **R** | roll a new seed and build the world from it |
| **S** | take a screenshot |
| **V** | start a recording, or stop the one running |
| **H** | colour the world by temperature, or back by material |

The panel drives the same state as the shortcuts, so the two stay in step.
Its materials, brushes and tools sit three to a row, and a name too long for
its button is cut short and shown whole when the mouse is over it. The panel
is never taller than the window: whatever does not fit scrolls, with the
wheel over the panel or its scroll bar. The help text is folded away under
Help at the bottom.
On a touchscreen, a finger draws as the mouse does; a second finger landing
beside it ends the stroke and starts a pinch, which zooms as the two spread
and looks around as they move together.

The window opens on the whole world and zooms in up to thirty-two times,
about ten pixels a cell on a desktop, which is enough to watch a single
grain tumble. Zooming happens about the cursor, so whatever is under it
stays put, and the view never shows past the edge of the world. A notch of
the wheel, the keys and the slider glide the view to where it is going
rather than jumping there, while a drag or a pinch moves the picture under
the cursor or fingers straight away. The panel's
View section has the same zoom as a slider, about the middle of the window,
and a button to fit the world again. The tools work as they do at any zoom:
the brush lands where the cursor is over the world, and a sweep of the wind
tool covers fewer cells when zoomed in, so a gust blown up close is a
gentler one.

The world runs at a quarter speed up to four times real time, on the panel's
slider or by halving and doubling with the keys. Pausing stops the ticks and
nothing else: the brushes and the wind tool still work on a frozen world, so a
scene can be set up and then let go. Unpausing carries on from where it stopped
rather than catching up on the time it spent paused. Stepping runs exactly one
tick, a reaction pass and three movement passes, and leaves the world paused,
so a grain can be watched fall a cell at a time; pressing it while the world is
running pauses it first.

## Screenshots and recordings

The panel's Capture section, or the S and V keys, save what is on screen to a
`captures` folder in the directory the game is run from, named after the
time they were taken. A screenshot is the next frame; a recording runs from
one press to the next. Both are the world alone, without the panel, at half
the grid's resolution, 1500 by 750 on a desktop with each pixel the average
of a two-by-two block of cells, whatever size or shape the window is and
however far in it is zoomed. The
grid's own resolution would be four and a half million pixels a frame, more
than a window shows and more than the encoders can keep up with at sixty
frames a second. The line at the foot of the panel says where each one went.

Each has a format box beside it. A screenshot is lossless WebP or PNG; a
recording is lossless animated WebP, GIF, or animated PNG. WebP is the
default for both, being the smallest by some way. The animated PNG keeps the
`.png` extension, so a viewer that does not know about the animation shows
the first frame as a still. A recording's format is read when it starts, so
the box is greyed out until it stops.

A recording takes thirty frames a second, whatever the display runs at, and
each frame is compressed as it comes back from the GPU, so a recording is
as long as you like and holds no more in memory than what has been
compressed so far. The encoding runs on its own thread; if it falls behind
the frames it catches up after Stop, and the panel says when the file is
done.

Every format writes only what changed. A frame of sand is mostly the same
as the one before it, so after the first frame each one is the rectangle
that differs, with the pixels inside it that did not change left
transparent, and a world that is mostly still costs almost nothing a frame.
libwebp works that out for itself; the GIF and PNG writers do it by hand.

WebP and PNG keep every colour. A GIF holds 256 a frame, and a scene can
have more, so those are chosen: a colour keeps its palette entry from frame
to frame once it has one, so a still pile of sand stays still rather than
twinkling as each frame picks slightly different shades, and the palette is
only built again, from the frame in hand, when something with no close match
in it comes into the scene, such as the first lava. That is a one-frame
shift at the moment the scene itself changed, and that frame is written
whole. A PNG screenshot with 256 colours or fewer, which most are, is
written with a palette too, at a byte a pixel; the animated PNG cannot be,
since a PNG has one palette for the whole file and a recording can pass 256
colours as materials come into the scene.

## On a phone

The same program runs on Android and iOS, and it is the same program: the
kernels, the materials, the plugins and the panel are all there. What
changes is the size of the world and the shape of the screen.

A phone's GPU has a fraction of a desktop's memory bandwidth, and the wind's
two dozen passes a tick are paid for in exactly that, so the world is cut to
about six hundred thousand cells, an eighth of the desktop grid. It is built
in the shape of the screen the first time the app opens, so a phone held
upright gets a world taller than it is wide, about 520 by 1150 cells on a
typical one, and nothing is stretched out of shape. The app is locked
upright for the same reason. The brush slider and the wind tool's smallest
gust scale with the width, so the largest brush is still a twentieth of the
world.

The panel opens folded away to its title in the top corner, below the status
bar; tap it to open it, and drag it up and down to scroll. Its buttons are
taller, for a thumb. Two fingers pinch to zoom and drag to look
around, as on a map. There is nothing to drop a file on, so a
plugin goes in the app's `plugins` folder and loads the next time the game
opens, and captures land in a `captures` folder next to it. On iOS that is
the app's Documents folder, which the Files app shows; on Android it is the
app's folder under `Android/data`, which a file manager or a USB cable
reaches. Screenshots and recordings work as they do on a desktop, at half
the grid's resolution, so about 260 by 575 pixels.

Sending the app to the background takes the window away and coming back
gives it another; the world is kept through it, and only the surface it is
drawn on is made again.

Building for either is under [Building](#building). Android is part of each
release; iOS builds and runs, on the simulator or a phone, but needs a
signing identity to go anywhere, so it is not released here.

## Plugins

A plugin is one JavaScript file. Drop it on the window and it loads on the
spot. Leave it in a `plugins` folder in the directory the game is run from
(on a phone, the app's own folder; see [On a phone](#on-a-phone)) and it
loads at startup. Twenty-five are built into the binary and always there,
from [`src/plugins/`](src/plugins/): `hydrochloric.js` and `sulfuric.js`
add the two acids, `fire.js` and `steam.js` add fire and steam, `wood.js` adds
wood and leaves and the rules that make them burn, `smoke.js` adds what they
give off as they do, `blacksand.js` adds what lava becomes where water
quenches it, `char.js` adds what sulfuric acid leaves of wood,
`hydrogenchloride.js` adds the gas the two acids give off, `salt.js` adds
salt, salt water and the yellow flame, `sulfate.js` adds sodium sulfate and
the crystals it grows, `ice.js` adds ice and snow and what salt does to them,
`dryice.js` adds dry ice and carbon dioxide, `oil.js` adds oil and the way it
burns, `sulfur.js` adds sulfur, its gas and the acid that makes, `glass.js`
adds glass and the glass melt, `disk.js` is
the plain brush,
`spray.js` a brush that sprinkles grains, `fan.js` a tool that blows an
updraft, `torch.js` a tool that heats and one that cools, `meteor.js`,
`tsunami.js` and `gammaray.js` the three disasters, `worlds.js` the four
landscapes and `caverns.js` the fifth. They are ordinary scripts that go through the same
loader as a dropped file, so they double as worked examples.

A script has a `sandy` object in scope and registers things through it:

```js
const acid = sandy.material({
    name: "Acid",             // shown in the picker
    color: [120, 230, 60],    // r, g, b
    jitter: 20,               // per-grain brightness variation, default 0
    density: 145,             // see "Adding a material" below
    mobile: true,             // default false
    passable: true,           // default true
    liquid: true,             // default false
    spread: 207,              // a liquid's runniness, default 0
    windborne: false,         // default false
    glow: true,               // default false
    draft: 0,                 // upward push on the air each tick, default 0
    tint: false,              // stain the air with its colour, default false
    hidden: false,            // keep it out of the picker, default false
    temperature: 20,          // its own temperature in °C; default the air's
    hold: 0,                  // how hard it pulls back to that, 0 to 255
    conduct: 160,             // how readily heat passes through it, default 64
});

// Stone next to acid dissolves, one tick in six.
sandy.rule({ actor: "Stone", trigger: acid, product: "Empty", look: "around", chance: 6 });

// Acid boils at 120°C, whatever heated it; no neighbour needed.
sandy.rule({ actor: acid, above: 120, product: "Steam" });

// Only near a flame, and only once it is warm.
sandy.rule({ actor: "Wood", trigger: "Fire", above: 150, product: "Fire", look: "around", chance: 4 });

// A tool: heats what the cursor is over, forty degrees a frame.
sandy.tool({
    name: "Match",
    onDrag: (t) => {
        sandy.heat(t.x, t.y, t.radius, 40);
    },
});

// A brush: paints the chosen material, its own way.
sandy.brush({
    name: "Dot",
    onDrag: (t) => {
        sandy.paint(t.x, t.y, 0, t.material);
    },
});

// A tool: does something else with the cursor. The N key picks it.
sandy.tool({
    name: "Fan",
    key: "N",
    onDrag: (t) => {
        sandy.wind(t.x, t.y, 30, 0, -4);
    },
});

// An event: runs by itself, once a tick. This one is a dripping tap.
sandy.event({
    name: "Drip",
    onTick: (e) => {
        if (e.tick % 60 === 0) sandy.paint(100, 0, 1, "Water");
    },
});

// A world: paints a whole landscape from a seed, in air at 30°C.
sandy.world({
    name: "Hills",
    ambient: 30,
    generate: (w) => {
        const hills = sandy.noise({ seed: w.seed, frequency: 0.01, octaves: 4 });
        for (let x = 0; x < w.width; x++) {
            const top = w.height * 0.6 - hills.at(x, 0) * 80;
            w.fill(x, top, x, w.height - 1, "Soil");
        }
    },
});
```

A material is referred to by its name, in any case, or by the id that
`sandy.material` returns. `look` is `ortho` (the default), `around`, `above`
or `below`, and `chance` is one in how many ticks the rule fires. A rule
fires `above` or `below` a temperature in °C, or between the two, and one
with a temperature needs no `trigger`: it fires on the heat alone. A rule
with both needs both. Registering
a name that is already taken replaces the old entry and keeps its place, so
dropping a file on the window a second time reloads it, and a plugin can
retune a built-in material or brush. Each load runs as a module of its own,
so a `const` at the top of a file is no trouble on reload.

A material's `temperature` is what a cell of it is painted at and what it
pulls back towards, by `hold` out of 255 every tick. At 0 it does not pull
at all: the cell takes whatever heat its neighbours give it and loses it
again slowly, drifting back to the world's temperature, not its own, so
molten glass painted at 900 cools and sets. At 255 it is pinned there, a
source of heat that nothing can cool. In between it is a source that can be
overcome: lava holds at 24 and fire at 12, enough to stay hot against cold
rock and cold air but not against the Frost tool, and a rule with `below`
says what becomes of it then. A material with no `temperature` is painted
at the air's. `conduct` is how readily heat
passes between a cell of it and its neighbours; the trade between two cells
goes at the lower of their two values, so a poor conductor insulates
whatever it touches. Rock conducts at 48, water and the acids at 160, and
the air and wood, both poor conductors, at 16.

A cell tries its material's rules in the order they were registered and
takes the first that matches, so a pair can have a rule for each way of
looking, the narrower one first. Registering a rule with the same actor,
trigger, look and temperature range as an old one replaces it and moves it
to the back of that order, which is how `steam.js` and `blacksand.js`
retune the built-in quench: the water side to boil off rather than set, the
lava side to shatter into sand rather than stone.

A brush and a tool are the same thing to the game: a function, `onDrag`,
that runs once a frame while the mouse is held with it picked. The difference
is in the panel, where a brush sits with the materials and is picked alongside
one, and a tool is picked instead. `t` carries the cursor cell (`x`, `y`),
where it was the frame before (`px`, `py`, the same place on the first frame),
`first`, the `radius` set in the panel, and the `material` chosen there. The
three things a script can do to the world are `sandy.paint(x, y, radius,
material)`, which is what the plain brush does with exactly those arguments,
`sandy.wind(x, y, radius, dvx, dvy)`, which is the wind tool, and
`sandy.heat(x, y, radius, degrees)`, which is the torch: it warms the
circle by that many degrees at the centre, fading to nothing at the rim,
and cools it if the number is negative.
`sandy.find(name)` gives a material's id or undefined, and `sandy.width` and
`sandy.height` are the grid. Whatever a script asks for is queued and applied
after it returns; a script is never handed the simulation.

A tool can ask for a `key`, one letter, which then picks it from the
keyboard and is listed in the panel's help. The letters the game uses
itself (C, F, G, H, R, S, V, W, X and Z) are refused, and so is one another
tool already has.

An event is a function, `onTick`, that runs before every tick of the world,
whether or not the mouse is doing anything. It is how something a click set
off goes on happening: the tool notes what was asked for in a variable of
the script, and the event carries it on a tick at a time. `e.tick` counts
the ticks. Ticks are what the panel's speed and pause govern, so an event
runs faster, slower or not at all along with the world. `onClear`, if it is
there, is called when the world has been cleared or replaced, so the event
can drop whatever it had under way. An event that throws says so at the
foot of the panel, once, and is left out until it is registered again.

An event cannot see the world, and there are three more things a script
can ask for that are made for working blind:

- `sandy.fill(x0, y0, x1, y1, material)` fills a rectangle, both corners
  included. A list of materials after that, `["Empty", "Leaves"]`, fills
  only the cells that hold one of them and leaves the rest alone. An
  object there can say the same as `over` and also cut the rectangle along
  a slanting line: `{ over: [...], below: [[x, y], [x, y]] }` fills only the
  part on or under the line through those two places, and `above` only the
  part on or over it.
- `sandy.ground({ through: [...] }, (ground) => { ... })` asks where the
  ground is. The function is handed an array with one number for every
  column: the row of the top of whatever is piled on the floor there, or
  the world's height if nothing is. Rock, a dune and a sea all count; air
  and gases do not, and neither do the materials listed as `through`,
  which is how the tsunami looks past the trees to the hill they stand
  on. A cave ends the pile, so over one the ground is the cave's floor.
  This is the
  one thing that is read back from the GPU for a script, so it is for the
  moment something starts and not for every tick. The answer comes as
  soon as the script that asked has returned.
- `sandy.shoot({ from: [x, y], to: [x, y], head, ... })` flies a projectile
  one leg of its flight. The projectile is a blob of the material `head`,
  `radius` cells about `from`, which the script paints once to launch it.
  Each call moves the blob along the line to `to`, leaving `trail` behind
  it, and stops it at the first thing in the way that is not air or a gas.
  Where it stops, everything within `coreRadius` cells becomes `core`, the
  air out to `blast` cells becomes `shell`, and the air is thrown outwards
  at `push` cells a tick. If there is no blob at `from`, because it has
  already hit something, nothing happens, so a script can go on calling it
  for the whole path it worked out and never needs to know where the flight
  ended. Only `from`, `to` and `head` have to be given.

A world is a function, `generate`, that runs once when the world is built
and is handed `w`: the `seed` from the panel, the grid's `width` and
`height`, and four ways to paint. Beside it, `ambient` is the temperature
the world's air is at, in °C, twenty if it does not say. `w.set(x, y, material)` puts down one
cell, `w.get(x, y)` reads one back (an id, or undefined off the grid),
`w.fill(x0, y0, x1, y1, material)` fills a rectangle with both corners
included, and `w.disk(x, y, radius, material)` a circle. Coordinates are
cells from the top left, and anything off the grid is quietly dropped.
Nothing reaches the GPU until the function returns, when the whole grid goes
across in one write, so a world can be painted a cell at a time. `w` is only
good for the one build it was made for. `Math.random` is the game's own
generator, reseeded from the seed before each build, so a script can scatter
things with it and the same seed will still give the same world.

`sandy.noise({ ... })` makes a noise field to shape the land with. Its
object takes `seed` (default 0), `kind` (`simplex`, the default,
`supersimplex`, `perlin` or `value`), `frequency` (default 0.01, so a feature
every hundred cells or so), `octaves` (default 1; more stack finer detail on
top), `gain` and `lacunarity` (how much quieter and how much finer each
octave is, 0.5 and 2 by default) and `ridged` (fold the octaves into ridges
rather than hills). The result has `n.at(x, y)`, one value in about -1 to 1
at a cell, and `n.grid(width, height)`, every cell from the origin at once
as an array of rows read `rows[y][x]`, both counted from zero. The grid is
what FastNoise2 is for, and it fills the whole world's worth in a few
milliseconds.

A plugin material is data, exactly as the built-in ones are (see "A material
is data, not code" below). There is no per-cell function to write, because the
cells are stepped on the GPU, so a plugin material can be anything the
properties and the rules can express, and nothing they cannot.

A script that fails says so at the foot of the panel and in the log, and
whatever it registered before failing stays registered. The engine is
[QuickJS](https://github.com/quickjs-ng/quickjs), built into the binary,
with the standard JavaScript library and nothing that reaches outside it: no
file system, no network, no `import` of anything but the script itself. The
game adds `console`, whose output goes to the log, `print` as another name
for `console.log`, and `assert(condition, message)`.

## Scripting

The game can be driven by a JavaScript file instead of the mouse: for a
test, an automation, a language model at the controls, or to try something
out from a terminal. A script runs in the window, where it can be watched
and the mouse still works between its calls, or with no window at all:

```sh
sandy-3 demo.js                # in the window, which stays open afterwards
sandy-3 --headless test.js     # no window: run it and exit
sandy-3 --headless -e 'sim.generate("Forest", 7); console.log(sim.count("Water"))'
echo 'sim.step(60); console.log(sim.ticks())' | sandy-3 --headless -
```

Headless, the process exits with a status of 1 if the script fails, and the
error says which line, so a script with `assert` in it is a test and a folder
of them is a test suite. `console.log` goes to stdout. A headless run starts
on an empty world; in the window the script starts once the usual landscape
has been built, and finds it as it is on screen.

A script has the plugin API, `sandy`, in scope (see [Plugins](#plugins)), so
it can register materials and brushes of its own, and a `sim` object that
drives the game:

```js
sim.fill(0, sim.height - 4, sim.width - 1, sim.height - 1, "Stone");
sim.paint(500, 60, 14, "Sand");
const before = sim.count("Sand");
sim.step(400);
const world = sim.snapshot();
assert(world.count("Sand") === before, "no sand was lost on the way down");
assert(world.highest("Sand") > 400, "and it reached the floor");
sim.screenshot("heap.png");
```

| Function | What it does |
|----------|--------------|
| `sim.width`, `sim.height` | the grid, in cells |
| `sim.step(n)` | run `n` ticks, one by default, there and then |
| `await sim.frame(n)` | let `n` frames go by, one by default; see below |
| `sim.pause()`, `sim.resume()`, `sim.paused()` | the panel's pause |
| `sim.speed(x)` | the panel's speed, set if given; returns it |
| `sim.ticks()` | how many ticks the world has run |
| `sim.paint(x, y, radius, material)` | a disk, as the plain brush paints one |
| `sim.fill(x0, y0, x1, y1, material)` | a rectangle, both corners included |
| `sim.wind(x, y, radius, dvx, dvy)` | a gust, as the wind tool blows one |
| `sim.heat(x, y, radius, degrees)` | warm a disk, as the torch does; negative cools |
| `sim.ambient(degrees)` | the air's temperature in °C, set if given; returns it |
| `sim.clear()` | empty the world and still the air |
| `sim.generate(world, seed)` | build a world by name, from a seed or a rolled one; returns the seed |
| `sim.stroke({ ... })` | drive a brush or a tool along a path, as the mouse would |
| `sim.pick({ ... })` | set what the panel has picked |
| `sim.snapshot()` | the world and the wind at this moment, read back |
| `sim.get(x, y)` | the material at one cell, or undefined off the grid |
| `sim.temperature(x, y)` | the temperature at one cell in °C, or undefined off the grid |
| `sim.count(material)` | how many cells hold a material |
| `sim.screenshot(path)` | save a picture, written before it returns; returns the path |
| `sim.record(path)`, `sim.stop()` | a recording, from the one to the other; both return the path |
| `sim.plugin(path)` | load a plugin file, as dropping it on the window would |
| `sim.materials()`, `sim.brushes()`, `sim.tools()`, `sim.worlds()` | what there is |
| `sim.quit()` | end the script, and close the window if there is one |

Every call does its work before it returns, so a script reads top to bottom
and `sim.count("Sand")` is a number, not a promise. The one exception is
`sim.frame`, which has to hand the window back to its event loop, so it
returns a promise and is awaited; top-level `await` works, since a script
runs as a module. A material is a name, in any case, or an id, as it is for
a plugin. Coordinates are cells from the top left, and a fraction is rounded
down. A path with no name for a screenshot or a recording goes to the
`captures` folder in the panel's format; with one, the extension picks the
format. A snapshot has `width`, `height` and `ticks`, and `get(x, y)`,
`temperature(x, y)`,
`count(material)`, `bounds(material)` (`[x0, y0, x1, y1]` with both corners
included, or undefined), `highest(material)` and `lowest(material)` (the top
and bottom rows holding it, or undefined), `center(material)` (`[x, y]`, or
undefined) and `wind(x, y)` (`[vx, vy]` in cells per tick). `sim.get` and
`sim.count` each read the world back from the GPU, so a script with many
questions about the same moment takes one snapshot and asks it.

`sim.stroke` takes an object: `path`, a list of `[x, y]` points with one
frame of the stroke per point; `brush` or `tool` by name, `Wind` being the
game's own, or neither for whatever the panel has picked; and `material` and
`radius`, which also default to the panel's. `sim.pick` takes `material`,
`brush`, `tool` and `radius`, any of them, and sets the panel as clicking
would. `sim.materials()` is a list of records with `id`, `name`, `color` and
the properties a plugin gives a material; the other three are lists of names.

A step and a frame are different things. `sim.step` runs ticks, exactly and
at once, which is what a test wants. `sim.frame` lets time pass as the game
keeps it: in the window the frames are real ones, drawn with the world
running at the panel's speed unless it is paused, so a script can be watched;
headless, a frame is a sixtieth of a second on a clock of the script's own,
which runs the same ticks the window would at that speed. A recording takes
its frames from the same time, thirty a second of it, so `sim.record`, a few
hundred frames and `sim.stop` make the same animation with a window or
without one. Headless, `sim.stop` waits for the file, and a recording still
running when the script ends is finished before the process exits; in the
window the file is finished a moment later and the panel says when. A
screenshot is written before the call returns either way.

A call the game refuses, a material that does not exist or a file that
cannot be written, is an ordinary exception thrown at the line that asked, so
`try`/`catch` catches it and an uncaught one ends the script with the line
number. `sim` is for the script alone: a brush's `onDrag`, run by
`sim.stroke`, cannot call it. Scripts get the same sandbox plugins do, with
`sim` added and `console` going to stdout; the files a script needs go
through `sim.screenshot`, `sim.record` and `sim.plugin`.

## Run it

```sh
cargo run --release
```

It needs a GPU with compute shaders, so Vulkan, Metal or D3D12. `sandy-3
--help` lists the few arguments, all of them about running a script (see
[Scripting](#scripting)).

### What it computes on

The kernels name no graphics API. When the game starts it asks CubeCL for the
most capable runtime the build has that this machine can use, and the kernels
are compiled for that one. A plain build has one runtime, wgpu, which covers
every GPU the game can draw with; the rest are Cargo features, because each
wants its own toolchain on the machine that builds it.

| Runtime | Feature | What it is for |
| ------- | ------- | -------------- |
| wgpu    | always there | Any GPU with compute shaders. The kernels are compiled to Metal's shading language on a Mac or an iPhone, to SPIR-V on Vulkan on Linux and Windows, and to WGSL anywhere else or when the native compiler cannot be used. |
| CUDA    | `cuda`  | NVIDIA cards. |
| ROCm    | `rocm`  | AMD cards. ROCm has to be installed to build it. |
| Metal   | `metal` | Apple GPUs through Metal directly, without wgpu in between. On an M4 it runs a tick no faster than wgpu does, so it is only used when asked for by name. |
| CPU     | `cpu`   | No GPU to compute on: the kernels compiled to machine code and run on every core. About twenty times slower than the GPU on an M4, so a last resort. |

```sh
cargo run --release --features cuda
```

With more than one built in, they are tried in the order CUDA, ROCm, wgpu,
Metal and last the CPU, and the first that finds hardware to run on is the one
used. `SANDY_COMPUTE` picks one by name instead, `wgpu`, `cuda`, `rocm`,
`metal` or `cpu`, and the game stops with the reason if that one is not built
in or has nothing to run on:

```sh
SANDY_COMPUTE=wgpu cargo run --release --features cuda
```

`RUST_LOG=sandy_3=info` shows which one it came up on, in a line like
`simulating with wgpu<msl> and drawing on Apple M4 (Metal)`.

wgpu is the only runtime whose memory the renderer can read where it lies, so
on it the world never leaves the GPU. On the others the world is copied to the
renderer before each frame (see [Drawing](#drawing)), which is worth paying
only when the runtime is enough faster at the tick to cover it.

wgpu, Metal and the CPU have all been run on a Mac, where they give the same
world down to the last cell. The SPIR-V compiler, CUDA and ROCm have not been
run at all: the Linux and Windows builds compile and link with SPIR-V in, and
that is as far as they have been taken. If SPIR-V gives trouble on a machine,
taking the `wgpu-spirv` block out of `Cargo.toml` puts that build back on
WGSL.

Each [GitHub release](https://github.com/playforge-coding/sandy-3/releases)
also carries prebuilt binaries for Linux (x86_64), macOS (Apple silicon) and
Windows (x86_64), and an APK for Android (arm64). The release is made by
hand; the workflow in `.github/workflows/release.yml` sees it get published,
builds each platform and attaches the archives. The built-in plugins are
compiled in, so the binary on its own is the whole program.

The APK is signed with the key in the repository's `ANDROID_KEYSTORE_BASE64`,
`ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS` and `ANDROID_KEY_PASSWORD`
secrets when they are set, and with a debug key made on the runner when they
are not. A debug key is different every time, so a phone that has one build
on it has to uninstall it before it will take the next.

## How it works

```
src/
├── materials/      One file per material, plus the tables the kernels read
│   ├── mod.rs        MaterialInfo, Rule, and the id order
│   ├── empty.rs      air (id 0)
│   ├── sand.rs       a powder
│   ├── stone.rs      a solid
│   └── …             water, lava, soil
├── kernels.rs      The simulation, as compute kernels written in Rust
├── sim.rs          The GPU buffers the world lives in, and the pass order
├── device.rs       Bringing the GPU up, and picking what the kernels run on
├── gpu.rs          The renderer, which needs no window, and the surface, which does
├── scene.wgsl      Draws the world straight out of the cell buffer
├── bloom.wgsl      Gives the emissive materials their halo
├── capture/        Screenshots and recordings
│   ├── mod.rs        what is wanted of each frame, and the threads that write
│   ├── png.rs        PNG and animated PNG, chunk by chunk
│   ├── gif.rs        GIF, and the palette that holds still
│   └── webp.rs       lossless WebP, through libwebp
├── plugins.rs      JavaScript plugins: the `sandy` object, the engine and the loader
├── worldgen.rs     The canvas a world is painted on, and the noise (FastNoise2)
├── plugins/        The built-in plugins, compiled into the binary
│   ├── hydrochloric.js  an acid that eats rock
│   ├── sulfuric.js   an acid that boils water
│   ├── fire.js       a gas, and the rules that put it out
│   ├── steam.js      a gas, and the rules that boil water into it
│   ├── wood.js       wood and leaves, and the rules that burn them
│   ├── smoke.js      a gas, and the rules that char fuel into it
│   ├── blacksand.js  a powder, and the rule that quenches lava into it
│   ├── char.js       a solid, and the rules that soak acid into wood to make it
│   ├── hydrogenchloride.js  a gas that sinks, and the rules that make and dissolve it
│   ├── salt.js       a powder, the salt water it makes, and a yellow flame
│   ├── sulfate.js    a powder, its solution, and the crystals that grow from it
│   ├── ice.js        ice and snow, how they thaw, and salt melting them
│   ├── dryice.js     a solid held cold, and the gas it boils off into
│   ├── oil.js        a liquid that floats on water, and how a pool of it burns
│   ├── sulfur.js     a powder that melts and burns blue, its gas, and the acid
│   ├── glass.js      sand melted with sodium, and what it sets into
│   ├── disk.js       the plain brush
│   ├── spray.js      a brush
│   ├── fan.js        a tool
│   ├── torch.js      a tool that heats, and one that cools
│   ├── meteor.js     a tool that launches a meteor, and the event that flies it
│   ├── tsunami.js    a tool that starts a wave, and the event that rolls it
│   ├── gammaray.js   a tool that calls down a beam, and the event that drives it
│   ├── worlds.js     four landscapes from one generator
│   └── caverns.js    a world from a sheet of noise
├── scripting.rs    The control API: the `sim` object, and the host behind it
├── headless.rs     Running a script with no window
├── cli.rs          The command line
├── ui.rs           The egui control panel
├── view.rs         The zoom, and which part of the world the window shows
├── app.rs          winit window, input and the event loop
├── mobile.rs       What differs on a phone: the folders, the log, the Android entry
├── lib.rs          Module wiring
└── main.rs         The entry point
android/
├── lib/            The Android side as a crate: a shared library with `android_main`
└── app/            The Gradle project that wraps that library in an APK
ios/
├── Info.plist      The app bundle's manifest
└── build.sh        Build, bundle, and install on the simulator or sign for a phone
```

### A material is data, not code

In a CPU falling-sand engine a material is a trait object with an `update`
method. That does not survive the trip to a GPU, because the whole grid is
stepped by one compute kernel and a kernel cannot call back into Rust.

So a material here is *data*. `sand.rs` is one `MaterialInfo` and nothing else:
a colour, a density, and a few flags saying whether it moves, whether other
things can push through it, whether it flows sideways and whether it rides the
wind. `water.rs` adds a `Rule`, which says what a cell turns into when something
is next to it. The two kernels read those tables and never mention a material by
name.

That means adding a material is a new file and one line in `materials::table()`,
with no kernel change at all, as long as the existing properties describe it.
It is also what makes plugins cheap: a material a script adds is one more row
in the same tables, which are rewritten on the GPU there and then. The props
table is sized for every id a cell could hold from the start, so a new material
is a write into the buffer already bound; the rules table is rebuilt at its new
length. The trade is real though: a material that needs genuinely new behaviour needs a
new property and a few lines in a kernel to act on it, where the CPU version
would have let it write whatever it liked in its own `update`.

### A tick

One tick is the wind's own passes, then `react` once, then `movement` three
times. Before any of that the plugins' events are run, and whatever they
asked for is done, so a meteor has moved and a wave has been laid down by
the time the world steps.

**`react`** is where the heat moves and the material rules fire. A cell's
word holds its material in the low byte, a grain of colour in the next, a
liquid's heading in one bit above that, and its temperature in twelve bits
above that, in kelvin, so the temperature is swapped about with the cell
when it moves. Each tick every cell trades heat with its four neighbours: a
share of the difference between them, the share being the lower of their
two conductivities, and a quarter of that per neighbour. Both cells of a
pair work that out from the same snapshot, so the trade balances and heat
is conserved. The cell then pulls towards its material's own temperature
by its hold, or, if it has no hold, a 1024th of the way back to the world's
temperature, which is the leak that lets buried rock cool. The sums are in
whole degrees, with the rounding dithered by the kernel's hash so that a
difference of one degree still closes.

Then the rules. Every reaction is written from one
cell's point of view: a water cell that can see lava next to it becomes stone.
Lava says the mirror image of that, and between them the pair turns to rock
wherever the two meet (the built-in plugins then retune both halves, to steam
and to black sand). Writing it that way means no cell ever writes to another
one, so the whole grid can be decided at once from a single snapshot. The rules
are grouped by the material they apply to, and each material's row in the
props table says where its rules start and how many there are, so a cell only
looks at the rules for what it is; most of the world is air, sand and stone,
which have none, and those cells are done after one read of the rules. A
rule is tested against the temperature the cell has just arrived at, and
one with no trigger needs no neighbour. A product keeps the cell's
temperature, unless the material made has one of its own, which it starts
at: black sand comes away from a quench as hot as the lava was, and steam
comes off at the boil whatever made it.

The four neighbour reads for the heat are the one cost every cell now pays
whether or not it has rules. It comes to a few percent of the tick, since
the neighbours are in the same rows the pass is already reading.

**`movement`** is where things fall. The usual CPU trick, scanning the grid
bottom to top and moving one cell at a time, is exactly what a GPU cannot do, so
this cuts the grid into two-by-two blocks and gives one invocation the whole
block. It reads four cells and writes those same four, so no two invocations
ever argue over a cell and nothing needs locking. The cut shifts by one cell on
alternate passes, so a cell that sat on a block edge one pass sits in the middle
of one the next and nothing sticks to the seams. That is a Margolus
neighbourhood, the usual way to run a cellular automaton in parallel.

Inside a block, four things can move a cell, tried in order: it falls, it
tumbles off a pile, a liquid creeps sideways to find its level, and the wind
shoves it. A thick liquid only gets to tumble on some passes, with odds taken
from its runniness, which is what lets lava stand in a mound and ooze down a
slope where water sheets off it. A liquid cell keeps the way it is heading
in a bit of its own word and runs that way until it meets something, a wall
or more of itself, and turns round, so water levels off in a straight run
rather than a random walk, which took four times as long for every doubling
of the distance. A gas takes a fresh coin for its heading each pass instead,
which is what keeps a flame licking about rather than leaning one way. A strong enough wind also stops a cell falling in the first place,
which is what lets a gust pick sand up rather than only nudge it along; a gust
blowing across a surface counts as lift too, so it kicks loose grains up off
the ground and keeps what it has picked up in the air for as long as it blows
hard. Gravity is one test shared by all of them: a heavier cell above a
lighter one trades places, if the one that moves is mobile and the one it moves
into is passable. Sand falling through air, sand sinking through water and water
floating on lava are all that same test with different numbers.

Because a block can only move a cell as far as its own corner, one pass moves
anything at most one cell. Three passes a tick is what sets how fast things
fall.

Every pass reads one buffer and writes the other, never the same one. That is
what makes the result independent of the order the GPU happens to schedule the
invocations in. `react` plus three movement passes is an even number of swaps,
so the live world is back in the same buffer by the time the frame is drawn.

### The wind

The wind is a second field, kept at half the grid's resolution: one velocity
per two-by-two block of cells, in cells per tick. Air is smooth at that scale,
and every pass over it is then a quarter of the work it would be over the
grid, which is most of what lets a world this size keep time. The wind tool
stamps a soft blob of velocity into it, and every tick the field is run
through the usual small fluid solver, the one sandspiel's wind also uses, in
four kernels. `swirl` measures how fast the air is spinning and winds the
eddies back up, since carrying a field along on a grid smears its spin away
first. `flow` moves the field along by itself, by asking each cell where its
air was a tick ago and taking the velocity from there, and lets it fade a
little. `pressure` measures where air is piling up and relaxes towards the
pressure that would stop that: ten sweeps a tick, each a pass over the red
cells of a chessboard and then the black, so the solve works in one buffer
and each pass sees the last one's answers, starting from most of the previous
tick's. `project` subtracts that pressure's gradient, which leaves the air
incompressible and is what turns a stamped puff into a travelling gust with
eddies at its edges. A block is as open as the most open of its four cells:
solid through, it holds no wind at all, and sand and water drag on it, so a
wall deflects a gust and a heap sends it up and over, while the air over a
surface blows as freely as it did with a wind cell per grid cell. Fire and
steam feed it: `flow` also adds each material's draft,
an upward push per cell per tick, so a plume of either is a source of wind,
and the pressure solve turns that into a column of updraft above it.
The air also carries a tint, a colour and a strength per wind cell, which
`flow` carries along exactly as it carries the wind and lets fade. A block
with a tinting material in it, which is steam or smoke, is pulled towards that
material's colour every tick.

`movement` then reads the finished field. A block takes the strongest wind at
any of its four corners, so a grain on the surface of a heap feels the air
blowing over it rather than the calm inside the pile.

The renderer reads the same field and draws moving air as a dusty haze over the
sky, stronger the faster it blows, so a gust can be seen curling about even
where there is nothing for it to move. Where the air carries a tint, the haze
is drawn in that colour instead, and shows faintly even in still air.

### Drawing

There is no grid texture to upload. `scene.wgsl` binds the simulation's cell
buffer to a fragment shader, which reads the cell under each pixel and looks its
colour up in the same table the kernels use, so the world never leaves the GPU
between the tick that wrote it and the frame that shows it. That draws at the
grid's own resolution; `bloom.wgsl` pulls out the cells flagged as emissive,
blurs them twice, adds them back over the scene and fits the result to the
window, with nearest-neighbour sampling when the window is bigger than the
grid so grains stay crisp, and linear when it is smaller, since dropping every
few columns of a grid this size would make falling sand shimmer. Lava keeps
its halo either way. Zooming is done in that last step: the scene and its
glow are drawn once at the grid's resolution whatever the zoom, and the
composite is told which rectangle of them to fit to the window, so a zoomed
frame costs the same as a whole one and a grain blown up is a crisp square.

That holds when the kernels run through wgpu, which is the usual case: the
renderer then draws with the very device the simulation computes on. On a
build that computes with CUDA, ROCm, Metal's own runtime or the CPU, the world
is in memory wgpu cannot see into, so the renderer keeps buffers of its own
and the world is copied into them before each frame is drawn.

A frame that a screenshot or a recording wants gets one more pass: the same
composite drawn again into an offscreen image at the grid's resolution, which
is copied into a buffer the CPU can read. The read is not waited for; the
buffer is collected a frame or two later, once the GPU says it is done, so a
recording does not hold the frame rate up. What comes out of it is exactly
the sRGB bytes the composite wrote, ready for a file.

### The world is bigger

The grid is 3000 by 1500 on a desktop, four and a half million cells and
thirty-six times the area of Sandy 2's, which is most of the point. At sixty
ticks a second, each one a reaction pass and three movement passes, that is
over a billion cell updates a second. The size is a value rather than a
constant, chosen when the world is made: the kernels take it as an argument,
the renderer sizes its images from it, and a phone asks for a smaller one
(see [On a phone](#on-a-phone)).

The wind is what would make that too slow. It is a couple of dozen passes a
tick, and at this size the buffers no longer fit in the GPU's cache, so every
pass is paid for in memory traffic. Three things keep it in check: the wind
runs on a grid half the size each way, its pressure solve works in place on
every other cell rather than bouncing between two buffers, and the spin and
the divergence are measured inside the kernels that need them rather than in
passes of their own. The grid's own passes are trimmed too: a cell only
walks the rules for its own material, and the kernels are launched without
the bounds checks CubeCL would otherwise add, since they check every index
themselves. Headless on an Apple M4, a tick of a forest
world takes about seven milliseconds, the heat being a third of one of
those, so the world runs at full speed with room to spare and at double
speed too.

## Adding a material

1. Create `src/materials/dirt.rs` (copy `sand.rs`):

   ```rust
   use super::MaterialInfo;

   pub const INFO: MaterialInfo = MaterialInfo {
       name: "Dirt",
       color: [110, 78, 48],
       jitter: 22,
       density: 170,
       mobile: true,
       passable: true,
       liquid: false,
       spread: 0,
       windborne: false,
       glow: false,
       draft: 0,
       tint: false,
       hidden: false,
       temperature: None,
       hold: 0,
       conduct: 48,
   };
   ```

2. `mod dirt;` it in `src/materials/mod.rs` and add `dirt::INFO` to `table()`.
   Its position is its id, so do not reorder the entries above it.
3. To make it react with something, add a `RULES` constant (copy `water.rs`) and
   extend `materials::rules()`.

`density` is the whole of the sinking rule: a mobile material displaces any
passable one lighter than it. `spread` is a liquid's runniness: how readily it
creeps sideways, and how readily it slumps off a heap of itself, so a low one
builds a mound and a high one runs flat. The built-in liquids follow their
real viscosity on a log scale, halving for every tenfold rise from water's
255: hydrochloric acid, about twice as thick as water, is 207, sulfuric acid,
about 25 times as thick, is 95, and lava, about a hundred thousand times as
thick, is 8. `glow` flags it for the bloom pass, and
`windborne` decides whether a breeze can carry it while it is falling and how
little of a gust it takes to lift it once it has landed.
Anything else that moves at all still gets its surface ruffled by a stiff gust.
`draft` is the upward push a cell gives the air it sits in every tick, in
hundredths of a cell per tick; it is zero for everything but fire, steam and
smoke. `tint` makes the air a cell sits in take on its colour, which the haze
then shows. `hidden` keeps a material out of the picker and off the number
keys, for an in-between state that only another material should make, like
the soaked char that carries sulfuric acid into wood. `temperature`, `hold`
and `conduct` are its heat, as described under [Plugins](#plugins): what it
is painted at and pulls back to, how hard, and how readily heat passes
through it.
A density below air's makes a material rise instead of fall, and one that is
also a liquid licks sideways as it climbs, which is all a gas is here. One a
little above air's, less than 16 more, sinks into the air slowly, with odds
that grow with the difference, and drifts about once it has landed rather
than running flat: a heavy gas.

## Not here yet

Sandy 2 has a good deal more: clouds, rain, seeds that sprout trees, and
creatures that walk over the grid. None of that is here. This is the
elements, the tools, the disasters, the worlds and the capture, on the GPU,
and the rest can follow.

## Building

[sccache](https://github.com/mozilla/sccache) is needed before any of this will
run, because `.cargo/config.toml` sets it as the compiler wrapper for everyone
who checks the repo out:

```sh
cargo install sccache
```

Without it every cargo command stops at `could not execute process sccache
rustc -vV`. A C compiler is needed as well, because QuickJS, the JavaScript
engine the plugins and scripts run in, is built from source by the `rquickjs`
crate, so nothing has to be installed for it, and so is libwebp, which writes
the WebP screenshots and recordings. The world generator's noise is
[FastNoise2](https://github.com/Auburn/FastNoise2), a C++ library that the
`fastnoise2` crate bundles and builds with CMake, so `cmake` and a C++17
compiler have to be on the path too; the first build takes a minute longer
for it. Setting the variable to nothing turns the wrapper off for a single
command, without touching the checked-in config:

```sh
RUSTC_WRAPPER= cargo build
```

```sh
cargo build           # debug
cargo test            # runs the real kernels, so it needs a GPU
cargo fmt && cargo clippy
```

### The toolchain

`rust-toolchain.toml` pins nightly, and the dev profile is built with the
[cranelift](https://github.com/rust-lang/rustc_codegen_cranelift) backend, which
is faster than LLVM at producing unoptimised binaries. That is the only reason
for nightly; nothing in the code needs it.

Dependencies go through cranelift too, bar a few. egui rasterises glyphs with
`vello_cpu`, which reaches for NEON through `fearless_simd`, and cranelift has
no aarch64 lowering for some of those intrinsics, so a debug build of those
crates aborts the moment the first glyph is drawn. `Cargo.toml` names
`fearless_simd`, `vello_common` and `vello_cpu` and keeps them on LLVM. All
three are needed: `fearless_simd` is generic, so its code lands in whichever
crate instantiates it, and naming only `fearless_simd` leaves the trapping
instructions sitting in the two vello crates.

The rest are the parts of CubeCL's compiler that define its operations:
`pliron`, `cubecl-ir` and `cubecl-cpp`, and with the `cpu` feature on
`pliron-llvm`, `cubecl-llvm` and `cubecl-cpu` too. Each operation is
registered in a linker section, and with cranelift's output the macOS linker
gives up on them with "custom section index overflow", so they stay on LLVM
as well.

On an M-series Mac that takes a clean debug build from 56s to 47s, and the
`target` directory it leaves behind from 2.8GB to 2.3GB. Most of both is
CubeCL, which brings a compiler of its own along.

### sccache

`.cargo/config.toml` also points `rustc-wrapper` at sccache, which keeps built
artefacts in a cache outside `target`. The two settings solve different halves
of the same problem: cranelift makes a fresh compile quicker, and sccache means
a compile that has been done before does not happen again at all. A `cargo
clean` followed by a rebuild costs 22s rather than the 47s above, because every
crate comes back out of the cache.

The cache key covers the codegen backend, so the split above survives it: the
LLVM crates never get handed an object that was built with cranelift. It
is worth knowing anyway when a build behaves oddly, and `sccache --show-stats`
is the first place to look. Clearing it is `sccache --zero-stats` for the
counters and `rm -rf ~/.cache/sccache` (`~/Library/Caches/Mozilla.sccache` on
macOS) for the artefacts.

The one thing it does spoil is timing a build. `cargo clean` no longer means a
cold build, so any measurement of compile time wants the `RUSTC_WRAPPER=` above
to switch the wrapper off for that run. The 56s and 47s figures were taken that
way.

The release workflow uses the same wrapper. The
[sccache-action](https://github.com/mozilla-actions/sccache-action) puts
sccache on each runner, and `SCCACHE_GHA_ENABLED` keeps its cache in the
GitHub Actions cache rather than on the runner's disk, so crates built for one
release come back out of the cache for the next. The build's `sccache
--show-stats` step is the place to look when a release build takes longer than
it should.

The tests drive real compute kernels on a real adapter, so a machine with no
usable GPU cannot run them.

### Android

The app is the same crate built as a shared library, which the system's
`NativeActivity` loads and calls `android_main` in. That entry point is the
one thing in the small crate under `android/lib`; the Gradle project under
`android/app` is a manifest and a build file, with no Java or Kotlin in it.
It needs the Android SDK with an NDK, platform 36 and build tools in it,
[cargo-ndk](https://github.com/bbqsrc/cargo-ndk), Gradle 9, a JDK, CMake
and Ninja. `android sdk install ndk/30.0.16248370 platforms/android-36
build-tools/36.1.0 platform-tools` installs the SDK side. `android` is the
Android CLI, which can be installed on its own and also comes with the
command line tools from version 22.0 on. Use it rather than `sdkmanager`,
which Google has deprecated and which warns about it every time it runs.
Note that the CLI names packages with slashes where `sdkmanager` used
semicolons, so `ndk;30.0.16248370` becomes `ndk/30.0.16248370`. `ANDROID_HOME` points Gradle and
cargo-ndk at the SDK, and `ANDROID_NDK_ROOT` points CMake, building
FastNoise2, at the NDK.

The release workflow is the exception for now. It sets up the SDK with
[setup-android](https://github.com/android-actions/setup-android), which
still calls `sdkmanager` inside, so its log has the deprecation warning in
it. That is expected and harmless: `sdkmanager` still works, and the action
already handles what has actually broken so far (the removal of the old
`tools` package, which v4 skips). Moving the workflow to the Android CLI by
hand would mean replacing the action with our own steps for installing the
command line tools, accepting the licenses and setting up the paths, and
the CLI still leans on `sdkmanager` for licenses in places. It also exits
successfully when a package is not found, so a mistyped version would not
fail the step and would only show up later in the build. So the workflow
stays on the action until the action moves to the CLI itself, or until
Google sets a date for removing `sdkmanager`.

```sh
rustup target add aarch64-linux-android
cargo install cargo-ndk
export ANDROID_HOME=~/Library/Android/sdk            # wherever it is
export ANDROID_NDK_ROOT=$ANDROID_HOME/ndk/30.0.16248370

cargo ndk -t arm64-v8a -P 28 --link-libcxx-shared \
    -o android/app/src/main/jniLibs build --release -p sandy-3-android
(cd android && gradle assembleRelease)
adb install android/app/build/outputs/apk/release/app-release.apk
```

`--link-libcxx-shared` is for FastNoise2, which is C++ and whose build
script links the C++ runtime on desktops only; cargo-ndk links the NDK's and
copies it into the APK beside the library. QuickJS's Rust bindings are
generated at build time for Android, which is what libclang is needed for;
the NDK's headers want the API level on the target triple bindgen hands
clang, so `.cargo/config.toml` gives it one, and the level there matches
the `-P` above.
The APK is signed with the key in the `ANDROID_KEYSTORE_FILE`,
`ANDROID_KEYSTORE_PASSWORD`, `ANDROID_KEY_ALIAS` and `ANDROID_KEY_PASSWORD`
variables when they are set, and with Gradle's debug key otherwise. The log
is on logcat, under the tag `sandy`:

```sh
adb logcat -s sandy RustStdoutStderr
```

### iOS

There is no Xcode project. The binary a desktop runs is built for the iOS
target and put in a folder with `ios/Info.plist`, which is all an app bundle
is, by `ios/build.sh`. It needs Xcode, for the SDK and the simulator.

```sh
ios/build.sh sim       # build, install on the booted simulator, launch with the log
ios/build.sh device    # build for a phone and sign the bundle
```

The simulator needs no signing. A phone needs a development signing identity
and a provisioning profile for `com.playforge.sandy3`, given to the script as
`IOS_SIGNING_IDENTITY` and `IOS_PROVISIONING_PROFILE`, and the bundle then
installs with `xcrun devicectl device install app`. The C++ runtime
FastNoise2 needs is linked by the `rustflags` for the two iOS targets in
`.cargo/config.toml`, for the same reason as on Android.

One thing in the script is a workaround. UIKit from the iOS 27 SDK stops an
app at launch if it has not adopted the UIScene lifecycle, and winit 0.30
has not, whereas an app built against the 26 SDK is let through with a
warning. What UIKit goes by is the SDK version stamped on the binary, so the
script stamps 26 on it with `vtool`. That can go once winit does scenes.
