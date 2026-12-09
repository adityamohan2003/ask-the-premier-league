# About this app's data

## Data source and licence
The match results come from the openfootball project (github.com/openfootball/football.json), a free, public-domain (CC0) dataset of football results. This app uses the English Premier League 2024/25 file, which contains all 380 matches with dates, kick-off times, full-time scores and half-time scores.

## What the data covers
The data covers only the 2024/25 Premier League season, from 16 August 2024 to 25 May 2025. It contains results and scores only. It does not contain goal scorers, players, attendance, transfers, injuries, betting odds or any other season or competition. Questions about those things cannot be answered from this data.

## How the match reports are made
The short match reports in this app are generated automatically by a Python function from the score data (full-time and half-time scores). They are not written by journalists and they contain no information beyond the scores, the date and the matchday.

## How questions are answered
Questions about numbers, totals, rankings and the league table are answered by running a read-only SQL query on the matches table. Questions about a specific match story, the competition rules or this dataset are answered by searching the documents with embeddings (retrieval-augmented generation). Questions outside this scope are politely refused.
