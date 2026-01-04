import { Matrix } from 'ml-matrix';
import { fcnnlsVector } from 'ml-fcnnls';
import axios from 'axios';
import dotenv from 'dotenv';

dotenv.config();


//dataset would come from spot API
import dataset from './dataset/midwest.json' with { type: "json" };
const tbaEventCode = "2025ilch";

// uncomment to chop data (eg. only 20% of midwest)
// dataset.splice(Math.floor(dataset.length * 0.5));

//get tba data
const tbaResults = (await axios.get(`https://www.thebluealliance.com/api/v3/event/${tbaEventCode}/matches`, {
    headers: {
        'X-TBA-Auth-Key': process.env.TBA_API_KEY
    }
})).data;

const averageAllianceScore = tbaResults.reduce((sum, match) => sum + (match.alliances.blue.score + match.alliances.red.score), 0) / (tbaResults.length*2);

//load tmps into a more usable structure, scores and scouterId grouped by match then team
const matches = {};

for (const tmp of dataset) {
    const tba_key = `${tbaEventCode}_qm${tmp.matchNumber}`;
    if (!(tba_key in matches)) {
        matches[tba_key] = {};
    }
    matches[tba_key][tmp.robotNumber] = {
        scouter: tmp.scouterId.replaceAll(" ", "").toLowerCase(),
        scores: tmp.scores // from scores transformer
    }
}

// build error reports
const allianceMatchErrors = [];
const scouters = new Set(); //set of everyone who scouted at least one match

for (const match of tbaResults) {
    // scouters
    const blueTeams = match.alliances.blue.team_keys.map(t => parseInt(t.replace("frc", "")));
    const redTeams = match.alliances.red.team_keys.map(t => parseInt(t.replace("frc", "")));
    const blueScouters = [];
    const redScouters = [];

    // tba scores without penalties
    const redScoreTba = match.score_breakdown.red.autoPoints + match.score_breakdown.red.teleopPoints;
    const blueScoreTba = match.score_breakdown.blue.autoPoints + match.score_breakdown.blue.teleopPoints;
    let redScoreSpot = 0;
    let blueScoreSpot = 0;

    // fill spot data
    for (const team of blueTeams) {
        if (matches?.[match.key]?.[team]) {
            blueScoreSpot += matches[match.key][team].scores.total || 0;
            blueScouters.push(matches[match.key][team].scouter);
        }
    }

    for (const team of redTeams) {
        if (matches?.[match.key]?.[team]) {
            redScoreSpot += matches[match.key][team].scores.total || 0;
            redScouters.push(matches[match.key][team].scouter);
        }
    }

    // add score difference report
    if (blueScouters.length === 3) {
        allianceMatchErrors.push({
            id: match.key + "_blue",
            scouterIds: blueScouters,
            error: blueScoreSpot - blueScoreTba,
            absError: Math.abs(blueScoreSpot - blueScoreTba),
            percentError: Math.abs(blueScoreSpot - blueScoreTba) / (blueScoreTba) * 100.0
        });
        for (const scouter of blueScouters) {
            scouters.add(scouter);
        }
    }
    if (redScouters.length === 3) {
        allianceMatchErrors.push({
            id: match.key + "_red",
            scouterIds: redScouters,
            error: redScoreSpot - redScoreTba, // you could also include some component errors here (eg. auto, teleop, endgame) to better understand weaknesses
            absError: Math.abs(redScoreSpot - redScoreTba),
            percentError: Math.abs(redScoreSpot - redScoreTba) / (redScoreTba) * 100.0
        });
        for (const scouter of redScouters) {
            scouters.add(scouter);
        }
    }
}


// estimate scouter OPRs to approximate the solution to: A(scouterOpr) = b
const A = [];
const b = [];
const scoutersArray = Array.from(scouters).sort(); //sets are unordered, this gives us a stable order

for (const allianceMatchError of allianceMatchErrors) {
    const row = [];
    scoutersArray.forEach(scouterId => {
        if(allianceMatchError.scouterIds.includes(scouterId)) {
            row.push(allianceMatchError.absError);
            row.push(1.0);    
        } else {
            row.push(0.0);
            row.push(0.0);    
        }
    });
    A.push(row);
    b.push([allianceMatchError.absError]);
}

// scouter oprs - non-negative least squares solution
const scouterOpr = fcnnlsVector(new Matrix(A), new Matrix(b).getColumn(0)).K.to1DArray();

// the even indices are the scouter oprs m factors and the odd indices are the scouter oprs b factors
const scouterOprM = [];
const scouterOprB = [];
for (let i = 0; i < scouterOpr.length; i += 2) {
    scouterOprM.push(scouterOpr[i]);
    scouterOprB.push(scouterOpr[i + 1]);
}

// print scouter OPRs
console.log("ScouterID, OPR M, OPR B, Median Abs Error, Samples");
for (let i = 0; i < scoutersArray.length; i++) {
    const scouterErrors = allianceMatchErrors.filter(e => e.scouterIds.includes(scoutersArray[i]));
    const medianError = scouterErrors.sort((a, b) => a.absError - b.absError)[Math.floor(scouterErrors.length / 2)].absError; // sort them and find the length/2 th error.

    //calculate mix factor for mixing median and opr:
    const mixFactor = Math.pow(1.35, 1-scouterErrors.length); //more samples = less mix, constant is tunable

    //final adjusted error score (lower is better)
    const adjustedOpr = scouterOpr[i] * (1 - mixFactor) + medianError * mixFactor;

    console.log(`${scoutersArray[i]}, ${scouterOprM[i].toFixed(3)}, ${scouterOprB[i].toFixed(3)}, ${medianError.toFixed(3)}, ${scouterErrors.length}`);
}