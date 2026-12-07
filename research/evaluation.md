Title: Generalist Gaming Agent

URL Source: https://www.kaggle.com/competitions/generalist-gaming-agent/overview/evaluation

Markdown Content:
menu

[Skip to content](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/evaluation#site-content)

[![Image 1](https://www.kaggle.com/static/images/new-site-logo-light.svg)](https://www.kaggle.com/)

Create

​

*   [Home](https://www.kaggle.com/) 
*   [Competitions](https://www.kaggle.com/competitions) 
*   [Benchmarks](https://www.kaggle.com/benchmarks) 
*   [Arenas](https://www.kaggle.com/arenas) 
*   [Game Arena](https://www.kaggle.com/game-arena) 

*   [Data Hub](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/evaluation#)  

*   [More](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/evaluation#)  

menu

[Skip to content](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/evaluation#site-content)

[![Image 2](https://www.kaggle.com/static/images/new-site-logo-light.svg)](https://www.kaggle.com/)

​

[Login](https://www.kaggle.com/account/login?phase=startSignInTab&returnUrl=%2Fcompetitions%2Fgeneralist-gaming-agent%2Foverview%2Fevaluation)[Sign Up](https://www.kaggle.com/account/login?phase=startRegisterTab&returnUrl=%2Fcompetitions%2Fgeneralist-gaming-agent%2Foverview%2Fevaluation)

Kaggle uses cookies from Google to deliver and enhance the quality of its services and to analyze traffic.

[Learn more](https://www.kaggle.com/cookies)

OK, Got it.

[](https://www.kaggle.com/organizations/Generalist-Gaming)[GARC (Generalist Agent Research Collective)](https://www.kaggle.com/organizations/Generalist-Gaming) · Research Code Competition · 3 months to go

# Generalist Gaming Agent

Build an agent that can play unfamiliar games

![Image 3](https://www.kaggle.com/competitions/165501/images/header)

## Generalist Gaming Agent

Join Competition

more_horiz

[Overview](https://www.kaggle.com/competitions/generalist-gaming-agent/overview)[Data](https://www.kaggle.com/competitions/generalist-gaming-agent/data)[Code](https://www.kaggle.com/competitions/generalist-gaming-agent/code)[Models](https://www.kaggle.com/competitions/generalist-gaming-agent/models)[Discussion](https://www.kaggle.com/competitions/generalist-gaming-agent/discussion)[Leaderboard](https://www.kaggle.com/competitions/generalist-gaming-agent/leaderboard)[Rules](https://www.kaggle.com/competitions/generalist-gaming-agent/rules)

## Overview

Most AI agents only succeed in the single environment they were trained for, or in turn-based tasks that pause while the model thinks. You'll build one offline agent that plays real-time browser games and help solve a core industry bottleneck for live software agents that must act while the world keeps moving.

Start

13 days ago

Close

3 months to go

Merger

### Description

link

keyboard_arrow_up

Open an unfamiliar web game, glance at the controls, and you can start playing in seconds. You watch the screen and adjust your moves as you go. The game doesn't pause while you think.

For AI agents, that everyday skill is still surprisingly hard. Today's foundation models score well on text and vision benchmarks, yet most of those tasks wait patiently for a reply. Live games force an agent to plan ahead and react under partial information (seeing only the current screen rather than the full game state). When the clock keeps running, current models often act too late or get stuck repeating the same move.

In this competition, you'll build one offline agent to play 32 browser games across 10 genres, from platformers and shooters to puzzles and racing. Each game gives your agent a short brief of its goal and controls. Beyond that, the agent plays entirely offline using raw screen frames and mouse-and-keyboard input while the game runs. Four of the 32 games are available for practice, while the other 28 stay hidden until evaluation with their own rules and physics.

Your work will help advance agent architectures that balance fast action with deeper planning and train agents that don't pause the game to think. A strong agent learns the game as it plays and can adapt to ongoing changes.

### Evaluation

link

keyboard_arrow_up

Each game is scored from 0 to 1. A game's score measures its own kind of progress (points, money, levels reached, etc.). 0 means no progress beyond doing nothing. 1 means the agent matched the game's human baseline. Scores are capped at 1.

Every submission plays all 32 games. The public leaderboard is the average over 16 of them, including the four sample games. The private leaderboard is the average over the other 16, and it decides the final ranking.

### Getting Started

link

keyboard_arrow_up

Read the [Data tab](https://kaggle.com/competitions/generalist-gaming-agent/data) first. It explains how the games run, what your agent observes, which actions it can take, and how to submit.

Then build on one of the two starter notebooks in the [Code tab](https://kaggle.com/competitions/generalist-gaming-agent/code). One uses an LLM-based agent and the other uses a decision model. Either one gives you a working baseline to improve.

### Timeline

link

keyboard_arrow_up

*   **November 23, 2026** - Start Date.

*   **February 22, 2027** - Entry Deadline. You must accept the competition rules before this date in order to compete.

*   **February 22, 2027** - Team Merger Deadline. This is the last day participants may join or merge teams.

*   **March 1, 2027** - Final Submission Deadline.

All deadlines are at 11:59 PM UTC on the corresponding day unless otherwise noted. _The competition organizers reserve the right to update the contest timeline if they deem it necessary._

### Prizes

link

keyboard_arrow_up

*   1st Place - $16,000
*   2nd Place - $12,000
*   3rd Place - $9,000
*   4th Place - $7,000
*   5th Place - $6,000

### Code Requirements

link

keyboard_arrow_up

![Image 4](https://storage.googleapis.com/kaggle-media/competitions/general/Kerneler-white-desc2_transparent.png)

Submissions to this competition must be made through Notebooks. In order for the "Submit" button to be active after a commit, the following conditions must be met:

*   CPU Notebook <= 9 hours run-time
*   GPU Notebook <= 9 hours run-time
*   Internet access disabled
*   NVIDIA RTX Pro 6000 (96 GB) GPU is available for this competition
*   Freely & publicly available external data is allowed, including pre-trained models

Please see the [Code Competition FAQ](https://www.kaggle.com/docs/competitions#notebooks-only-FAQ) for more information on how to submit. And review the [code debugging doc](https://www.kaggle.com/code-competition-debugging) if you are encountering submission errors.

### Citation

link

keyboard_arrow_up

Benedikt Schink, Matin Urdu, Arian Urdu, Wayne Chi, Stephanie Milani, Chengshuai Shi, Martyna Plomecka, Yao Yan, Fei Fang, Chi Jin, Karthik Narasimhan, Kiran Vodrahalli, Seth Karten, and Ashley Oldacre . Generalist Gaming Agent. https://www.kaggle.com/competitions/generalist-gaming-agent, 2026. Kaggle.

Cite

## Competition Host

GARC (Generalist Agent Research Collective)

[](https://www.kaggle.com/organizations/Generalist-Gaming)

## Prizes & Awards

$50,000

Awards Points & Medals

## Participation

7,097 Entrants

1,960 Participants

1,880 Teams

13,002 Submissions

## Tags

[Agentic](https://www.kaggle.com/competitions?tagIds=17200-Agentic)[Games](https://www.kaggle.com/competitions?tagIds=2500-Games)

Custom Metric

Table of Contents

collapse_all

[Overview](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/abstract)[Description](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/description)[Evaluation](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/evaluation)[Getting Started](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/getting-started)[Timeline](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/timeline)[Prizes](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/prizes)[Code Requirements](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/code-requirements)[Citation](https://www.kaggle.com/competitions/generalist-gaming-agent/overview/citation)
