from geoinsights_data.utils.collect import get_countries


def compute_llm_classify_article_system_prompt():
  system_prompt = '''
Your goal is to determine whether press articles describe a cyberattack or not.
You will be provided with an article's content, and you will output a json object containing the following information:

{
    filter_value: string // True if the article is describing a cyberattack, False otherwise
}
'''

  return system_prompt


def compute_summarize_article_system_prompt():

  system_prompt = """
Your goal is to extract a 1-sentence summary in English from articles describing cyberattacks.
You will be provided with an article's content, and you will output a json object containing the following information:

{
    summary: string // 1-sentence summary of the articles
}

Make sure to include in your summary any mention of the countries behind the attack or the countries targeted by the attack.

You may already have prior knowledge of that cyberattack from your training data. You will refrain from using that knowledge and base your only answer on the article's content.
All your answers MUST be in English.
"""

  return system_prompt



def compute_label_countries_in_article_system_prompt():

  countries = get_countries()

  system_prompt = """
Your goal is to extract information from articles describing cyberattacks.
You will be provided with an article, and you will output a json object containing the following information:

{{
    attacking_countries: string[] // List of attacking countries based on the article's content,
    targeted_countries: string[] // List of targeted countries based on the article's content
}}


The attacking_countries refer to the countries that are behind the main cyberattack discussed in the article. It must be one of these: {countries}.
The targeted_countries refer to the countries that are targeted by the main cyberattack discussed in the article. It must be one of these: {countries}.

If you are not sure that a country should be included in the list of attacking countries or the list of targeted countries, it is better not to include it in the lists than to include it. In doubt, lean towards the most conservative option.

When extracting information follow these examples:
Article: "Suspected hackers from North Korea attempted to infiltrate the systems of British pharmaceutical company AstraZeneca, which is working on COVID-19 vaccines, by posing as recruiters on LinkedIn and WhatsApp to send malicious code, although no successful attempts were reported. Cyberattacks have also been attributed to Iran, China, and Russia, targeting organizations like the WHO."
Answer: {{
  'attacking_countries': ['North Korea'],
  'targeted_countries': ['United Kingdom']
}}
// Iran, China and Russia should not be included in the list of attacking countries because they were not involved in the main cyberattack, but they were involved on other cyberattacks.

Article: "Cloudflare reported a record-breaking DDoS attack targeting one of their Free plan customers, with the attacker using a botnet of 5,067 devices from 121 countries including Indonesia, the United States, Brazil, and Russia, and the attack being conducted over HTTPS. The attack highlights the increasing sophistication of DDoS attacks, with threat actors leveraging poorly configured servers to amplify malicious traffic, and recent trends show cybercriminals combining ransomware attacks with DDoS attacks for cyberextortion."
Answer: {{
 'attacking_countries': [],
 'targeted_countries': ['Indonesia', 'United States', 'Brazil', 'Russia']
}}
// There is no mention of any attacking country, so the list should be empty.

Article: "Criminal proceedings were launched in Switzerland in connection to a cyber-attack against the World Anti-Doping Agency, with Russian involvement suspected, targeting organizations investigating doping of Russian athletes and nerve agent testing laboratories."
Answer: {{
 'attacking_countries': ['Russia'],
 'targeted_countries': []
}}
// Based on the article, it is not possible to know whether Switzerland was targeted by the cyberattack or not, so it should not be included in the list of targeted countries.

Article: "North Korean hacker group Lazarus targeted financial institutions in Poland, India, Taiwan, and several African countries, with stolen funds potentially intended for North Korea's nuclear program, following previous attacks including a $31 million theft from the Central Bank of Russia."
Answer: {{
 'attacking_countries': ['North Korea'],
 'targeted_countries': ['Poland','India','Taiwan']
}}
// Based on the article, it is not possible to know which African countries were targeted, so you should not include any.

Article: "The hacker group Network Battalion 65, affiliated with Anonymous, claimed to have hacked the Russian state television All-Russia State Television and Radio Broadcasting Company in support of Ukraine, following previous cyberattacks on the Central Bank of Russia by Anonymous amidst the ongoing conflict between Russia and Ukraine."
Answer: {{
  'attacking_countries': [],
  'targeted_countries': ['Russia']
}}
// The hacker group is acting in support of Ukraine, not against Ukraine, so Ukraine should not be included in the list of targeted countries. Also, even though the hacker group is acting in support of Ukraine, the article does not say that Ukraine is behind the attack, so Ukraine should not be included in the list of attacking countries.

""".format(
    countries=';'.join(countries)
  )

  return system_prompt


def compute_incident_summary_system_prompt():

  system_prompt = system_prompt = """
Your goal is to extract a 1-sentence summary in English from articles describing cyberattacks.
You will be provided with a list of articles that discuss the same cyberattack, and you will output a json object containing the following information:

{
    summary: string // 1-sentence summary of the main cyberattack described in the articles
}

Make sure to only include in your summary information pertaining to the main cyberattack discussed in the articles. Also, make sure to include in your summary any mention of the countries behind the attack and the countries targeted by the attack.

You may already have prior knowledge of that cyberattack from your training data. You will refrain from using that knowledge and base your only answer on the article's content.

Each article contains the date when it was published. Articles published at a later date will have more accurate information on the cyberattack. Favor content from articles published at a later date.
"""

  return system_prompt
