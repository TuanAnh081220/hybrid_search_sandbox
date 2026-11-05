"""Every prompt in one place. All of them ask for a SHORT answer, because exact
match gives no credit for extra words ("London" scores, "He was born in
London." does not)."""

SHORT_ANSWER = ("Give a short answer: an entity, name, date, number, or yes/no. "
                "Not a sentence.")

FINAL_LINE = ("You may reason in up to three short sentences first. "
              "End with a final line of the form 'Answer: <short answer>'.")

CLOSED_BOOK = """Answer the question from your own knowledge.
{short}
{final}

Question: {question}"""

READ_PARAGRAPHS = """Answer the question using the paragraphs below.
{short}
{final}

Paragraphs:

{context}

Question: {question}"""

REACT_SYSTEM = """You answer questions by searching a collection of Wikipedia paragraphs.
Tools:
- search(query): returns the top {top_k} paragraphs for the query, with their titles.
- finish(answer): gives your final answer and ends the task.
Questions often need two facts, the second depending on the first (find the film's
director, then where that person was born). Search for one fact at a time with a
short query, read the results, then decide the next search. You have at most
{max_steps} turns. When you know the answer, call finish.
{short}"""

FORCE_ANSWER = ("You are out of searches. Answer now with what you have. "
                "Reply with one line: 'Answer: <short answer>'.")


def closed_book(question: str) -> str:
    return CLOSED_BOOK.format(short=SHORT_ANSWER, final=FINAL_LINE, question=question)


def read_paragraphs(question: str, context: str) -> str:
    return READ_PARAGRAPHS.format(short=SHORT_ANSWER, final=FINAL_LINE, context=context,
                                  question=question)


def react_system(top_k: int, max_steps: int) -> str:
    return REACT_SYSTEM.format(top_k=top_k, max_steps=max_steps, short=SHORT_ANSWER)


IRCOT_SYSTEM = """You answer questions by reasoning step by step over Wikipedia paragraphs.
Each turn write exactly one short sentence: the next step after the reasoning shown after 'A:'.
Never repeat a sentence. When the reasoning so far is enough to answer, your sentence is
'So the answer is: <short answer>.' {short}
If the paragraphs do not have a fact you need yet, still write your best next sentence about
it: more paragraphs will be searched for with that sentence.""".format(short=SHORT_ANSWER)

IRCOT_TURN = """{context}

Q: {question}
A:{reasoning}"""


def ircot_turn(context: str, question: str, reasoning: str = "") -> str:
    return IRCOT_TURN.format(context=context, question=question,
                             reasoning=f" {reasoning}" if reasoning else "")


# Three HotpotQA TRAIN questions (none is in the dev set), copied unchanged from the
# official IRCoT repository, https://github.com/StonyBrookNLP/ircot, file
# prompts/hotpotqa/gold_with_1_distractors_context_cot_qa_codex.txt
# (qids 5a754ab35542993748c89819, 5abfb3435542990832d3a1c1, 5a88f9d55542995153361218).
# Copyright the IRCoT authors, Apache License 2.0.
# Each demo: (paragraphs as (title, text), question, reasoning). The chat messages show the
# reasoning one sentence per turn (see ircot.py).
IRCOT_DEMOS = [
    ([("Mack Rides", "Mack Rides GmbH & Co KG, also known simply as Mack Rides, is a German company that designs and constructs amusement rides. Mack Rides in headquartered in Waldkirch, Baden-Württemberg, Germany. Mack Rides is one of the world's oldest amusement industry suppliers and builds all kinds of amusement devices including several types of flat rides, dark rides, log flumes, tow boat rides and roller coasters. The family that owns Mack Rides also owns Europa-Park."),
      ("Sweet Thing (Keith Urban song)", "\"Sweet Thing\" is a song co-written and recorded by Australian country music singer Keith Urban. It was released on 3 November 2008 as the first single from his 2009 album \"Defying Gravity\". It made its debut on the Hot Country Songs charts at number 30, becoming Urban's nineteenth Top 40 country hit, and on the chart week of 14 March 2009, it became his tenth number 1 single. This song also went on to win his third win for 2010 Grammy Award for Best Male Country Vocal Performance in 2010. This is Keith's first Top 40 hit on the Pop chart since Once in a Lifetime in 2006 and first Top 30 hit on the Pop chart since You'll Think of Me in 2004. The song was written by Urban and Monty Powell."),
      ("Lost Gravity (roller coaster)", "Lost Gravity is a steel roller coaster located at Walibi Holland in Biddinghuizen, Flevoland, the Netherlands. It was manufactured by Mack Rides and constructed by RCS GmbH. It opened to the public on 24 March 2016.")],
     "In what country was Lost Gravity manufactured?",
     "The Lost Gravity (roller coaster) was manufactured by Mack Rides. Mack Rides is a German company. So the answer is: Germany."),
    ([("Pierce Gagnon", "Pierce Gagnon (born July 25, 2005) is an American child actor, known for his roles in \"One Tree Hill\", \"Looper\", \"Wish I Was Here\" and \"Extant\"."),
      ("Looper (film)", "Looper is a 2012 American neo-noir science fiction thriller film written and directed by Rian Johnson, and produced by Ram Bergman and James D. Stern. It stars Bruce Willis, Joseph Gordon-Levitt, and Emily Blunt. It revolves around criminal syndicates using contracted killers called \"loopers\" to kill victims sent through time travel."),
      ("2048: Nowhere to Run", "2048: Nowhere to Run (known in Chinese and Taiwanese territories as 2048: No Escape or 2048: Nowhere to Escape; alteratively known as Blade Runner 2048) is a 2017 American neo-noir science fiction short film acting as a prequel to the feature film \"Blade Runner 2049\" and the sequel to short film \"\"; it was released on August 30, 2017, less than one month before the release of the feature film, and features Dave Bautista as \"Blade Runner 2049\" character Sapper Morton, alongside Orion Ben. The film was written by Hampton Fancher and Michael Green, who also wrote the feature film, and directed by Luke Scott, whose father Ridley Scott directed the original \"Blade Runner\" and is executive producer on the sequel \"Blade Runner 2049\".")],
     "Which American neo-noir science fiction has Pierce Gagnon starred?",
     "Pierce Gagnon has starred in One Tree Hill, Looper, Wish I Was Here and Extant. Of these, Looper is an American neo-noir science fiction. So the answer is: Looper."),
    ([("Sponge Cola", "Sponge Cola (sometimes spelled Spongecola) is a Filipino rock band formed in 1998. The band is composed of Yael Yuzon on vocals, Gosh Dilay on bass, Erwin Armovit on guitars and drummer Tmac Cruz."),
      ("Ultrablessed", "Ultrablessed (Stylized as ULTRABLESSED) is the 5th studio album of the Pinoy rock band Sponge Cola under Universal Records. The album is composed of 11 tracks, and it was released on January 31, 2014. This album shows the journey and friendship of the members of the band for the past 10 years and also shows some new and fresh musical arrangements and quality which shows the showmanship of Sponge Cola. The first single from the album is \"Kailangan Kita\"."),
      ("Hurricane No. 1", "Hurricane #1 are an English rock band, formed in Oxford in 1996. The band were formed by former Ride guitarist Andy Bell, along with vocalist / guitarist Alex Lowe, bassist Will Pepper and drummer Gareth \"Gaz\" Farmer. After releasing two albums, \"Hurricane #1\" (1997) and \"Only the Strongest Will Survive\" (1999), the band broke-up. Bell went to join Gay Dad and then eventually Oasis, while Lowe ventured into a solo career. Fronted by Lowe, the band reformed in 2014 and released their third album, \"Find What You Love and Let It Kill You\", in November 2015.")],
     "Which band formed first, Sponge Cola or Hurricane No. 1?",
     "Sponge Cola band was formed in 1998. Hurricane No. 1 was formed in 1996. Thus, Hurricane No. 1 band formed the first. So the answer is: Hurricane No. 1."),
]
