# Label audit (mechanical checks)

kb_answerable counts: {'True': 41, 'False': 13, 'None': 6}  (README says True 41 / False 13 / None 6)
messages with >=1 lead field: 21  (README says 21)

| id | check | finding |
|---|---|---|
| c002 | reference-arithmetic | reference contains ['9000'], only reachable by arithmetic over ['04-membership-pricing.md'] - verify by hand: 'Premium is NPR 8,500 per month, and at Jhamsikhel there is an extra NPR 500 per month for the rooftop studio, so NPR 9,000 per month. The one-time NPR 1,000 registration fee applies on monthly plans.' |
| c009 | phone-rule | labelled phone 7781920334 violates the tenant's own rule (97/98 mobile or 01 landline); message: 'Order id 7781920334 - I paid yesterday but my membership still shows inactive.' |
| c016 | reference-number | reference contains ['1000'] not in gold docs ['24-referral-corporate.md']: 'For 25 or more employees the corporate discount is 20% off any plan, invoiced to the employer on a minimum 6-month term. Employees still pay the NPR 1,000 registration fee unless the employer covers it. Corporate enquiries are handled by the sales desk - send the company name, number of employees, preferred branch and a contact phone number and the sales team calls back within 2 working days.' |
| c028 | reference-arithmetic | reference contains ['9000'], only reachable by arithmetic over ['05-mulya-suchi-ne.md', '04-membership-pricing.md'] - verify by hand: 'प्रिमियम मासिक रु. ८,५०० हो, र झम्सिखेलमा रुफटप स्टुडियोको कारण महिनाको रु. ५०० थप लाग्छ, जम्मा रु. ९,०००। मासिक योजनामा एक पटकको दर्ता शुल्क रु. १,००० पनि लाग्छ।' |
| c030 | answerable-no-evidence | kb_answerable=true but kb_doc_ids=[]; reference: 'तपाईंको सदस्यता अझै ४२ दिन बाँकी छ।' |
| c041 | reference-arithmetic | reference contains ['4500'], only reachable by arithmetic over ['04-membership-pricing.md', '05-mulya-suchi-ne.md'] - verify by hand: 'Monthly: Basic NPR 3,500, Plus NPR 4,500, Premium NPR 8,500. Registration fee NPR 1,000 one time, waived on 12-month plans.' |
| c059 | reference-number | reference contains ['5'] not in gold docs ['03-opening-hours.md']: 'Dashain ko sabai paanch din sabai branch banda huncha.' |
