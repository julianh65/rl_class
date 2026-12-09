"""Prompt text and the fixed response templates.

Two output modes:
  action  -> "Action: <word>"
  belief  -> "Belief: J=<d> Q=<d> K=<d>\nAction: <word>"
Only the digits and the action word are sampled; everything else is fixed text.
"""
import leduc as L
import opponents as O

RULES = (
    "You are playing heads-up Leduc poker for chips. The deck has two Jacks, two Queens and "
    "two Kings (J < Q < K). Each player antes 1 chip and gets one private card. There is a "
    "betting round, then one public card is revealed, then a second betting round. Bets and "
    "raises are 2 chips in round 1 and 4 chips in round 2, with at most two per round. Player 0 "
    "acts first in each round. At showdown a private card that pairs the public card wins; "
    "otherwise the higher card wins, and equal cards split the pot."
)

FORMAT = {
    "belief": (
        "Reply in exactly this format:\n"
        "Belief: J=<digit> Q=<digit> K=<digit>\n"
        "Action: <one legal action>\n"
        "The three digits (0-9) are your relative weights for the opponent's private card."
    ),
    "action": "Reply in exactly this format:\nAction: <one legal action>",
}

# Fixed response text. RESPONSE_PREFIX ends the prompt; SEGMENTS follow digit 1, 2, 3.
RESPONSE_PREFIX = {"belief": "Belief: J=", "action": "Action:"}
SEGMENTS = {"belief": [" Q=", " K=", "\nAction:"], "action": []}
ACTION_WORDS = ["fold", "check", "call", "bet", "raise"]


def legal_words(key):
    return [L.action_word(key, a) for a in L.LEGAL[key]]


def state_text(key):
    seat, card, public, r1, r2 = key
    contrib = L.contributions(r1, r2)
    own, opp = contrib[seat], contrib[1 - seat]
    r2_text = "not started" if public is None else (L.history_words(r2, seat) or "no actions yet")
    return (
        f"You are player {seat} ({'first' if seat == 0 else 'second'} to act each round).\n"
        f"Your private card: {L.RANKS[card]}.\n"
        f"Public card: {'not revealed yet' if public is None else L.RANKS[public]}.\n"
        f"Round 1 betting: {L.history_words(r1, seat) or 'no actions yet'}.\n"
        f"Round 2 betting: {r2_text}.\n"
        f"Pot: {own + opp} chips (you put in {own}, opponent {opp}). To call: {max(0, opp - own)}.\n"
        f"Legal actions: {', '.join(legal_words(key))}."
    )


NO_REPORT = "none"  # pass as the profile name to leave the scouting report out of the prompt


def user_message(key, profile_name, mode):
    report = [] if profile_name == NO_REPORT else [O.describe(O.ALL[profile_name])]
    return "\n\n".join([RULES, *report, state_text(key), FORMAT[mode]])


def response_text(key, mode, digits, action):
    word = L.action_word(key, action)
    if mode == "belief":
        return f"Belief: J={digits[0]} Q={digits[1]} K={digits[2]}\nAction: {word}"
    return f"Action: {word}"
