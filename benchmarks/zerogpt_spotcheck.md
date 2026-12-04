# ZeroGPT manual spot check

These are the first five dev entries in corpus order for which both the original and the saved UI output contain 250–400 words. Counts use whitespace splitting.

The originals come from [hard_eval_corpus.json](hard_eval_corpus.json). The saved outputs come from [hard_ui_quality.json](provenance/hard_ui_quality.json) and use the `human_first` preset.

This file is for independent manual evaluation. No commercial detector testing was performed for this spot check, and no scores are reported.

## dev-01

### Original (274 words)

```text
The optician had moved out in September, but the letter box was still bright from years of use. Every other bit of brass on Palmer Street had gone green. Anita ran her knuckle down the little flap and then bent to see whether it went directly through the door. She could see the opposite kerb.

"You'll want the back," said a voice. It belonged to a boy sitting on the sill of the next building, eating an orange with a spoon. "They put things through there since the man went."

There was no way through the passage without walking under the laundry. Anita let the wet corner of a shirt go across her forehead. Behind the shop stood three bins and a low door she remembered from the year she broke her glasses. The optician had come out of it without his apron and brought her inside to wait for her father. The waiting room clock had been three hours slow. She had believed it all afternoon.

An envelope had caught in the hinge, just above the ground. Anita had been sent for a brown one with a crease down the middle. This one was blue, with her own name written in a quick hand she couldn't place. It said please turn over in the corner where the stamp would go. She did. Someone had drawn a little diagram of the shop, the bins, and another door at the end of the yard where she remembered only a wall. She looked up. There was the wall. There, hanging above it and nearly lost in the drying shirts, was a small flight of iron steps.
```

### Saved UI output (280 words)

```text
In September, the optician had moved away, but the letter box was still bright from years of service. Every other bit of brass on Palmer Street had gone green. Anita ran her knuckle down the small flap And then bending to check whether it was right through the door. She could see the opposite curb.

"You'll want the back," said a voice. It belonged to a boy who was sitting on the threshold of the next building and ate an orange with a spoon. "They put things through there since the man went."

There was no getting through the passage without walking under the laundry. Anita let a wet corner of the shirt pass over her forehead. Behind the shop stood three bins and a low door which she remembered from the year she broke her glasses. The optician had gone out there without his apron and brought her in to wait for her father. The waiting room clock had been three hours slow. She'd believed it all afternoon.

An envelope had caught itself in the hinge, just above the ground. Anita had been sent for a brown one with a crease down the middle. This one was blue, written in quick shorthand with her own name, that she couldn't place. It said please turn over in the corner where the stamp would go. She did. Someone had drawn a small diagram of the shop and garbage can, as well as another door at the end of the yard, where she remembered only one wall. She looked up. There was the wall. There, hanging over him and apparently lost in the dry shirts, was a small flight of iron steps.
```

## dev-02

### Original (301 words)

```text
In the station yard a woman was selling persimmons out of a shallow wooden drawer. The drawer had holes where the handles had been and a tea towel laid along the bottom. I waited while she counted my change into one hand then out of it, and asked where I could hire a bicycle. She pointed at the building behind me. The hire shop had no sign and the man inside was washing one shoe in a basin.

I had wanted to ride along the lake but it took the best part of an hour to reach a place where I could see the water. There was a wall built out of spoiled tiles, their glazed sides turned in, and then a deserted hotel with hammocks still strung along the fence. At a gap in the wall I put down a foot and saw a string of white floats tilted all the same way by the current. A horse had eaten the grass down to the stones. I ate both persimmons there and folded the barrow woman's paper into the smallest square I could manage with sticky fingers.

By late afternoon the road had begun to climb and the water had disappeared again. I wheeled the bicycle the last half mile, past a row of low greenhouses whose plastic skins kept filling with wind. On the other side of the rise it was cold enough that I had to take my hands out of the holes in my sleeves to work the brakes. The hotel turned out to have another entrance up there, and someone had put a clean tablecloth on a table in the front window. I thought about stopping. I hadn't brought a light for the bicycle, so I used the last of the daylight to get back down.
```

### Saved UI output (296 words)

```text
In the station yard a lady was selling persimmons out of a shallow wooden drawer. The drawer showed holes where the handles had been, and a tea towel set along its bottom. I waited while she counted my change in one hand, then out of her and wondered where I could rent a bike. She pointed behind me to the building behind me. The hire shop had no sign and the guy inside was washing one shoe in a basin.

I had intended to ride along the lake. It took me the best part of an hour to reach a location where I could see water. There was a wall of broken tiles, its glazed sides turned inward, and then a deserted hotel with hammocks still chained along the fence. At a gap in the wall I went down a foot and found a string of white floats tilted all the same way by the current. A horse had eaten the grass down to the stones. Both persimmons I ate and folded the barrow woman 's paper into the smallest square I could manage with sticky fingers.

By late afternoon the road had started to rise and the water had disappeared again. The last half mile I cycled past a series of low greenhouses, whose plastic bodies filled with wind again and again. It was cold enough on the other side of the climb that I had to pull my hands out of the holes in my sleeves to operate the brakes. The hotel turned out to have another entrance there, and someone had set a clean tablecloth on a table at the front window. I thought about stopping. I didn't have any lights for the bike, so I used the last daylight to come down.
```

## dev-03

### Original (293 words)

```text
Behind the service hatch at the social club, my aunt kept a row of cups for people who had earned them by going there longer than anybody could remember. They were ordinary cups. Nobody had put a name on any of them. I was given a list on my first Tuesday and told to learn it before the whist players arrived. Mr. Howard had the thick white one, Elsie had china, and if you gave Fred anything with flowers on it, somebody would have to tell him about the time he was in the navy.

I was fourteen and thought I already understood the job. There are nineteen names on the list, I said, but only eighteen hooks. My aunt gave me the scissors and asked me to cut open a new bag of tea. I wanted an answer and didn't cut the bag all the way. When I tipped it, the tea shot sideways into the sink. We had to take the waste trap off and scrape it out with a fork.

It was almost nine when I found the nineteenth cup. It was upside down on a saucer beside the telephone, with four two-pound coins underneath. While my aunt put the milk in the fridge I took it down to the end of the room, to a small table where no one had been all evening. I put the money in the saucer. A man tapped me on the elbow and pointed across the street to the lit window of the flat above the butcher's. After that Tuesday I carried the cup over every week. The woman who lived there would open the door before I'd managed to cross the landing and tell me how many people had come to whist.
```

### Saved UI output (289 words)

```text
Behind the service hatch at the social club, my aunt had a number of cups for people they had earned by going there longer than anyone could remember. They were ordinary cups. Nobody got a name on any one of them. On the first Tuesday I was sent a list and I should learn it before the Whist players arrived. Mr. Howard had the thick white one, Elsie had china, and if you gave Fred anything with flowers on it, somebody would have to tell him about the time he was in the navy.

I was 14 and thought I understood the work. I thought there were 19 names on the list, but only eighteen hooks. My aunt gave me the scissors and asked me to open up a new tea bag. I needed an answer and did not cut the bag all the way off. When I tipped it, the tea shot sideways into the sink. We decided to remove the garbage trap and scrape it off with a fork.

It was nearly nine when I found the nineteenth cup. He was upside-down on a saucer between the phone, with four two-pound coins underneath. A small table where no one had been all night, while my aunt put milk in the fridge, I took it to the end of the table. I put the money in the saucer. A man touched me at the elbow and pointed across the street to the illuminated window of an apartment over the butcher's shop. After that Tuesday I carried the cup over every week. The woman living there would open the door before I managed to cross over to the landing and tell me how many people had come to whistle.
```

## dev-04

### Original (275 words)

```text
A wooden spoon lasts for years in a kitchen because no one has thought of a sensible way to tell when it is worn out. Its bowl goes black, the handle splits a little at the end, and you find it harder and harder to scrape an omelette out of a pan. You reach for it anyway. Now put a new wooden spoon beside it. For a while you have twice as many spoons and use only one.

We are supposed to get rid of things we don't use. This is good advice for a coat in the wrong size, particularly if someone else can wear it. It is harder to apply to the spoon. It is being saved for a wedding cake you may never make, or for the day you have enough people to dinner to need two pans of eggs. The old one could break tomorrow. At a certain point all these practical explanations give way to the frank admission that a new thing in a drawer is still a small pleasure, even when the drawer is shut.

To see how far the pleasure extends, try borrowing a spoon from a neighbour. You will enjoy taking it back. They will ask what you made with it and you'll have forgotten what an ordinary thing it was. This is a very cheap way of getting someone to admire your soup. It also leaves an empty place in the drawer that it would be absurd to hurry to fill. The next time you open it, the old spoon might lie at an angle, as a spoon will do with a little room to spare.
```

### Saved UI output (274 words)

```text
A wooden spoon lasts in a kitchen for years because no one has thought of a clever way to remember when it has worn out. Its bowl runs black, its handle bends a little at the end, and you find it harder and harder to pull an omelette out of a pan. You reach for it anyway. Then set a new wooden spoon beside it. For a while you have twice as many spoons and only use one.

We're supposed to get rid of stuff we don't own. It's a great advice for a coat of the wrong size, especially if someone else can wear it. It's harder to apply to the spoon. It is saved for a wedding cake that you may never bake or for a day when you have enough people to eat to need two pans of eggs. The old one could break tomorrow. At a certain time all these practical explanations give way to the frank realization that at a certain time even a new object in a drawer is still a small pleasure, especially when it is closed.

To see how long the enjoyment extends, try to borrow a spoon from a neighbor. You're gonna enjoy taking it back. They'll ask you what you've done with it and you've forgotten what was ordinary. This is a very cheap way to get customers to admire your soup. It also leaves an empty place in the drawer that would be absurd to rush to fill up. The next time you open it, the old spoon might sit at an angle, as a spoon will do with little room to spare.
```

## dev-05

### Original (266 words)

```text
When the railway opened at Bishop's Waltham in 1863, the terminus stood below the old market town. Anyone carrying a parcel down from the High Street had to allow for the walk as well as the train. What the railway offered was a connection at Botley, where passengers could join the line towards Fareham or Eastleigh. The branch was a short one, though distance counted for less than it had when everything beyond the town went by road.

The branch also made a difference to goods that could wait. A consignment of bricks would never bring in the money per pound that a sack of delicate fruit might, and it made no sense to carry bricks an extra mile by wagon if a truck could be loaded near the yard. The station's position therefore made something of a virtue of its distance from the shops. A horse coming from a works south of town had no business climbing a hill just to come down it again.

Passenger services ended in 1932. Freight continued for decades, which meant that the building ceased to have one of its public uses long before the line itself disappeared. There had been an awkward stretch in the life of the station when a resident could post a letter and plausibly see the bag go past on a railway, yet have to make the same journey by road. Take the passenger timetable out of the story and the line goes on serving the town for another generation. Take the freight receipts out of it and much of that generation's railway history vanishes.
```

### Saved UI output (275 words)

```text
When the railway in Bishop Waltham was constructed in 1863, the terminus was under the old market town. The person who carried a package down the high street had to allow the walk as well as the train. What the railway promised was a link to Botley where passengers could reach the line to Fareham or Eastleigh. Though distance counted less than it did when everything beyond the town came by road, the branch was a short one.

The branch also showed a difference in the goods which could wait. A wagon of bricks would never bring in the revenue per ton that might be seen from a sack of delicate fruit, and it made no sense to take bricks an extra mile by carriage if a truck could be loaded near the yard. The layout of the station therefore made something of a distance from the shops. A horse coming from a works south of town had no business ascending a hill just to get down it again.

Passenger services ended in 1932. Freight transport lasted for decades, which meant that the building lost one of its public uses long before the line itself ended. In the life of the station there had been an unpleasant distance where a resident could post a letter and see plausibly how the bag went into a railway line and still had to make the same journey on a road. The passenger timetable is taken out of the story and the line is left for another generation of serving the town. The freight receipts are removed from it and much of the railroad history of this generation disappears.
```
