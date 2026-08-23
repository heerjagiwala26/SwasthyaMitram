"""
Evaluates the intent classifier against a held-out labeled test set
(queries phrased differently from the training examples in data/intents.json)
and reports accuracy — a lightweight stand-in for the QA process a team
would run against the 80% accuracy KPI in the SIH25049 brief.

Run: python evaluate.py
"""
from nlu import IntentClassifier

TEST_SET = [
    ("what symptoms does dengue cause", "symptom_dengue"),
    ("i have joint pain and high fever since yesterday", "symptom_dengue"),
    ("mujhe tez bukhar aur sharir dard hai kya yeh dengue hai", "symptom_dengue"),
    ("shivering and sweating with fever", "symptom_malaria"),
    ("malaria ke lakshan bataiye", "symptom_malaria"),
    ("i have dry cough and lost my sense of smell", "symptom_covid"),
    ("corona ke lakshan kya hai", "symptom_covid"),
    ("my child has loose motions and vomiting", "symptom_diarrhea"),
    ("dast ho raha hai kya karu", "symptom_diarrhea"),
    ("i have been coughing for 3 weeks with blood", "symptom_tb"),
    ("tb ke lakshan kya hote hain", "symptom_tb"),
    ("what vaccines does my baby need at birth", "vaccination_schedule"),
    ("immunisation chart for infant", "vaccination_schedule"),
    ("bacche ko kaunsa tika lagta hai", "vaccination_schedule"),
    ("is there any outbreak near my village", "outbreak_alert"),
    ("kya mere ilake me koi bimari failii hai", "outbreak_alert"),
    ("how can i avoid getting sick", "prevention_general"),
    ("bimari se bachne ke tarike", "prevention_general"),
    ("i need the ambulance number", "emergency"),
    ("emergency helpline chahiye", "emergency"),
    ("hi there", "greeting"),
    ("namaskar", "greeting"),
    ("thanks for the help", "thanks"),
    ("dhanyavad", "thanks"),
    ("asdkjhaskjdh random gibberish text", "fallback"),
]


def main():
    clf = IntentClassifier()
    correct = 0
    print(f"{'Query':55s} {'Expected':20s} {'Predicted':20s} {'Conf':6s} Result")
    print("-" * 115)
    for text, expected in TEST_SET:
        predicted, confidence = clf.classify(text)
        ok = predicted == expected
        correct += ok
        print(f"{text[:53]:55s} {expected:20s} {predicted:20s} {confidence:.3f}  {'OK' if ok else 'WRONG'}")

    accuracy = 100 * correct / len(TEST_SET)
    print("-" * 115)
    print(f"Accuracy: {correct}/{len(TEST_SET)} = {accuracy:.1f}%  (target from brief: 80%)")


if __name__ == "__main__":
    main()
