# A Serving Robot That Thinks Before It Moves

A small Physical AI project: a serving robot in a highway rest-stop ramen shop, a tour bus group of 20 to 30 guests,
and children standing in the aisles. Claude Code built it from the shop owner's notes, written as a prompt.

Video: [Same Serving Robot, Half the Wait](https://youtu.be/EqIRENqTYAs) (NovaPunk AI on YouTube)

- **MuJoCo** (physics engine): the robot practises driving the aisles, 1,200 runs.
- **World model**: a small neural network learns from those runs how long any move takes (off by less than 0.2 s).
- **Monte Carlo**: thousands of random lunches make the crowd data nobody can measure in advance.
- **Planner**: tries every robot setting (160 of them) on those lunches and keeps the fastest.
- **Replay**: one lunch played back in MuJoCo, last week and this week side by side.

The shop, the group and the numbers are fictional. They come from the simulation, not from a real shop.

## Results in the video

Serving time per bowl (from the moment a bowl is ready at the counter until it is on the table), on the same 400
groups both weeks:

| | per bowl | less than last week |
|---|---|---|
| Last week: human fixed rules | 111 s | |
| AI setting only | 85 s | 24% |
| + "Please take the front seats first" | 57 s | 49% |
| + "Children, please take your seats" | 72 s | 35% |
| + "Please take a seat" on a blocked aisle | 79 s | 29% |
| This week: AI setting + all three | 50 s | 55% |

Two of these are assumptions, written down in `planner.py`: every group follows the first request, and half of the
standing children follow the second. Count what really happens in your shop and put your numbers in.

## The prompts

The whole project starts from the owner's notes, not from code:

1. `prompts/1_first_prompt.txt`: the shop, last week's problem, the robot's limits, the rules and what to build.
2. `prompts/2_ask_claude.txt`: after the first result, ask Claude what else could cut the serving time.
3. `prompts/3_update_prompt.txt`: the owner's decision: the robot asks the guests (three announcements).

To build it yourself, paste prompt 1 into Claude Code in an empty folder, then 2 and 3.
Your code will differ from this repo, and that's fine.

## Run this repo

Python 3.12, CPU only. On Windows:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS or Linux: `python3.12 -m venv .venv`, then `source .venv/bin/activate`.

Open `serving_robot.ipynb` in VS Code (or Jupyter) and run all cells. The full run takes about half an hour on a
laptop CPU, mostly the Monte Carlo search and the two replay videos. For a fast first try, set `QUICK = True` in the
first code cell (fewer runs, numbers a little different).

The notebook writes `data/` (driving data and the trained world model) and `outputs/` (pictures and videos).

## Files

| File | What it does |
|---|---|
| `serving_robot.ipynb` | the whole story: question, data, model, test, result |
| `shop.py` | the shop: 12 tables, aisles, the kitchen counter, the MuJoCo scene |
| `motion.py` | drives the robot in MuJoCo and measures how long each move takes |
| `trials.py` | collects the driving data (practice runs) |
| `world_model.py` | the world model: move -> seconds |
| `planner.py` | lunches, crowds, robot settings, announcements and the Monte Carlo search |
| `replay.py` | plays one lunch in MuJoCo and renders the video |

Made with Claude Code for the NovaPunk AI YouTube channel. MIT License.
