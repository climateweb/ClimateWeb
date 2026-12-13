import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

RHETORICAL_UPDATE_BATCH_SIZE = int(os.getenv("RHETORICAL_UPDATE_BATCH_SIZE"), 0)
DATA_SAMPLE_SIZE = int(os.getenv("DATA_SAMPLE_SIZE"))
HUGGING_FACE_API_KEY = os.getenv("HUGGING_FACE_API_KEY")
TWEET_FILE_PATH = os.getenv("TWEET_FILE_PATH")
TWEET_OUTPUT_FILE_PATH = os.getenv("TWEET_OUTPUT_FILE_PATH")
QWEN_MODEL = os.getenv("QWEN_MODEL")
ROBERTA_MODEL = os.getenv("ROBERTA_MODEL")
NUM_LABELS = int(os.getenv("NUM_LABELS"))
MAX_LENGTH = int(os.getenv("MAX_LENGTH"))
TRAIN_DATA_PATH = os.getenv("TRAIN_DATA_PATH")
VALIDATE_DATA_PATH = os.getenv("VALIDATE_DATA_PATH")
TEST_DATA_PATH = os.getenv("TEST_DATA_PATH")
MODEL_PATH = os.getenv("MODEL_PATH")
AUTO_GLUON_MODEL_PATH = os.getenv("AUTO_GLUON_MODEL_PATH")

R_LABEL_MAPPING = {
    "Emotive appeals": "0",
    "Logical reasoning": "1",
    "Positive self-construction": "2",
    "Negative representation of the other": "3",
    "Other": "100"
}

R_LABEL_DICT = {
  "0": "Emotive appeals",
  "1": "Logical reasoning",
  "2": "Positive self-construction",
  "3": "Negative representation of the other",
  "100": "Other"
}

R_LABEL_TRAD_DICT = {
  0: "Ethos_Expertise",
  1: "Ethos_Trustworthiness",
  2: "Ethos_Character",
  3: "Ethos_Attractiveness",
  4: "Ethos_Homophily",
  5: "Pathos_PsychologicalConnectedness",
  6: "Pathos_ParasocialInteraction",
  7: "Pathos_Engagement",
  8: "Logos_Structure",
  9: "Logos_Enthymemes",
  10: "Logos_Microblogging",
  11: "Mythos_Authenticity",
  12: "Mythos_Relatedness",
  100: "Other"
}

SYSTEM_MESSAGE_FOR_RHETORICAL = [{
	"role": "system", 
	"content": (
		"You are a linguistic analyst. Classify the following Tweet into ONE of the following rhetorical styles:\n"
		"- 0: Emotive appeals (emotive) — Speech that appeals to emotions through content or expression, aiming to evoke feelings such as anger, empathy, or sadness. i.e. The text employs emotionally charged language, affective keywords, or expressive cues intended to evoke emotions such as anger, sympathy, enthusiasm, or fear (e.g., strongly valence terms such as “PUA” or “joyful invitation”).\n"
		"- 1: Logical reasoning (logical) — Speech grounded in argumentation and reasoning (inductive or deductive), appealing to rationality, common sense, or evidence-based claims. i.e. The text presents factual information, evidence-based claims, structured arguments, or analytical explanations aimed at persuading through rationality and verifiability.\n"
		"- 2: Positive self-construction (pos. self) — Speech that builds the speaker’s credibility, trustworthiness, or moral authority. i.e. The text contains first-person references (e.g., “I,” “we,” “our,” “my”) used to highlight the speaker’s competence, credibility, achievements, or otherwise portray the speaker in a positive or self-enhancing manner.\n"
		"- 3: Negative representation of the other (neg. other) — Speech that undermines the credibility, authority, or morality of the opposing side or target group. i.e. The text includes criticism, accusations, derogatory statements, or any discourse aimed at undermining the credibility, morality, or legitimacy of an opposing party, individual, or group.\n"
		"Respond ONLY with the rhetorical style number (0–3). For example, return 0 if you classify it as Emotive appeals."
	)
}]

EXAMPLE_FOR_RHETORICAL = [
  {
    "role": "user",
    "content": "Fishermen around the world in trouble from climate change \\Climate change will cost the global fishing industry $10 billion per year... changes in ocean temperature, salinity, oxygen & sea ice levels will significantly drive down…    \""
  },
  {
    "role": "assistant",
    "content": R_LABEL_MAPPING["Logical reasoning"]
  },
  {
		"role": "user",
		"content": "Why Extreme Weather Events Are Increasing Due to Climate Change:  #climateaction   "
  },
  {
		"role": "assistant",
		"content": R_LABEL_MAPPING["Logical reasoning"]
  },
  {
		"role": "user",
		"content": "Find out what sustainability groups already exist near you, you may find new friends already working on projects in your area. Use the internet, community notice boards and word of mouth. #climatechange #climateaction "
  },
  {
		"role": "assistant",
		"content": R_LABEL_MAPPING["Emotive appeals"]
  },
  {
		"role": "user",
		"content": "New Year’s Resolution: Cool it! Make your new year’s resolution count! Read about everyday ways to reduce your carbon footprint:  and ways we can work globally to reduce emissions and cool our planet:  #NewYearsResolutions #StepUp2018 "
  },
  {
		"role": "assistant",
		"content": R_LABEL_MAPPING["Emotive appeals"]
  },
    {
		"role": "user",
		"content": "\\What is possible?\\\" That's the question everyone needs to ask themselves if we want to survive climate chaos, including our provincial decision makers. What will YOU do to help the fight against #ClimateChange in 2019? #MBpoli #MBleg   \""
  },
	{
		"role": "assistant",
		"content": R_LABEL_MAPPING["Emotive appeals"]
  },
  {
		"role": "user",
		"content": "We'd like to thank you for supporting #ReefCheck through last month's #WishUponASeaStar campaign! Thanks to your generous donations, we'll be able to combat #climatechange through our research projects in 2019. Keep up the great work protecting your reefs and happy new year! "
  },
  {
		"role": "assistant",
		"content": R_LABEL_MAPPING["Positive self-construction"]
  },
  {
		"role": "user",
		"content": "We have helped businesses save 318 tonnes CO2e - roughly that's  about three times as heavy as a Blue Whale & about half as heavy as Christ the Redeemer. Help contribute by checking whether your #SME is eligible! #EnergyEfficiency #news #NewYears2019 #ClimateChange#SmallBiz "
  },
  {
		"role": "assistant",
		"content": R_LABEL_MAPPING["Positive self-construction"]
  },
	{
    "role": "user",
    "content": "Can Someone Please Explain the Basic Plot of Game of Thrones to Donald Trump?The president doesn't realize the Wall fails and the whole thing is an allegory for the looming threat of climate change.     "
  },
  {
		"role": "assistant",
		"content": R_LABEL_MAPPING["Negative representation of the other"]
  },
    {
		"role": "user",
		"content": "Quick, Democrats, kill the economy! The post-Obama recovery has dreaded carbon emissions on the rise again:  \\green new deal\\\" is just what we need to bring on a recession and halt #climatechange#copolitics #tcot #gop #GreenNewDeal #GreenSocialism   \""
  },
  {
		"role": "assistant",
		"content": R_LABEL_MAPPING["Negative representation of the other"]
  },
]