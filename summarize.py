from transformers import AutoModelWithLMHead, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("mrm8488/t5-base-finetuned-summarize-news")
model = AutoModelWithLMHead.from_pretrained("mrm8488/t5-base-finetuned-summarize-news")

def summarize(text, max_length=150):
  input_ids = tokenizer.encode(text, return_tensors="pt", add_special_tokens=True)

  generated_ids = model.generate(input_ids=input_ids, num_beams=2, max_length=max_length,  repetition_penalty=2.5, length_penalty=1.0, early_stopping=True)

  preds = [tokenizer.decode(g, skip_special_tokens=True, clean_up_tokenization_spaces=True) for g in generated_ids]

  summary = preds[0]
  print("Generated Summary:")
  print(summary)
  return summary

  # return preds[0]

summarize("India suspends visas for Canadians as row escalatesIndia has suspended visa services for Canadian citizens amid an escalating row over the killing of a Sikh separatist on Canadian soil.Visa service provider BLS posted a message from India's mission blaming 'operational reasons' for the decision.Tensions flared this week after Canada said it was investigating 'credible allegations' linking India with the murder of the separatist leader. India angrily rejected the allegation calling it 'absurd'. Analysts say relations between the countries, which have been strained for months, are now at an all-time low. The message about the suspension of visas was first posted on the BLS website on Thursday. Important notice from Indian Mission: Due to operational reasons, with effect from 21 September 2023, Indian visa services have been suspended till further notice, it read. India's foreign ministry refused to comment on the matter and asked the BBC to refer to the BLS website. The move comes a day after India issued an advisory urging its citizens travelling to or living in Canada to exercise utmost caution in view of the growing anti-India activities and politically-condoned hate crimes and criminal violence in Canada.India sends the highest number of international students to Canada - in 2022, they made up 40% of total overseas students at 320,000.")
# summarize("After the sound and the fury, weeks of demonstrations and anguished calls for racial justice, the man whose death gave rise to an international movement, and whose last words — “I can’t breathe” — have been a rallying cry, will be laid to rest on Tuesday at a private funeral in Houston.George Floyd, who was 46, will then be buried in a grave next to his mother’s.The service, scheduled to begin at 11 a.m. at the Fountain of Praise church, comes after five days of public memorials in Minneapolis, North Carolina and Houston and two weeks after a Minneapolis police officer was caught on video pressing his knee into Mr. Floyd’s neck for nearly nine minutes before Mr. Floyd died. That officer, Derek Chauvin, has been charged with second-degree murder and second-degree manslaughter. His bail was set at $1.25 million in a court appearance on Monday. The outpouring of anger and outrage after Mr. Floyd’s death — and the speed at which protests spread from tense, chaotic demonstrations in the city where he died to an international movement from Rome to Rio de Janeiro — has reflected the depth of frustration borne of years of watching black people die at the hands of the police or vigilantes while calls for change went unmet.")