
import json 
# Extract English responses from crypto_data.txt
with open('c:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/data/crypto_data.txt', 'r', encoding='utf-8') as f:
    data = json.loads(f.read())
english_responses_data = set()
for item in data:
    resp = item.get('response', {}).get('english', '').strip()
    if resp:
        english_responses_data.add(resp)

# Extract English responses from crypto_dataset.txt
with open('c:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/data/crypto_dataset.txt', 'r', encoding='utf-8') as f:
    dataset = json.loads(f.read())
english_responses_dataset = set()
for item in dataset:
    resp = item.get('response', {}).get('english', '').strip()
    if resp:
        english_responses_dataset.add(resp)


# Find responses present in crypto_data.txt but absent in crypto_dataset.txt
absent_in_dataset = set([r for r in english_responses_data if r not in english_responses_dataset])
# Find responses present in crypto_dataset.txt but absent in crypto_data.txt
absent_in_data = set([r for r in english_responses_dataset if r not in english_responses_data])

# Save to files
with open('c:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/data/absent_in_dataset.txt', 'w', encoding='utf-8') as f:
    for r in absent_in_dataset:
        f.write(r + '\n')

with open('c:/Users/admin/OneDrive/Desktop/cryptocs/crypto_expert/data/absent_in_data.txt', 'w', encoding='utf-8') as f:
    for r in absent_in_data:
        f.write(r + '\n')

print('English responses in crypto_data.txt absent in crypto_dataset.txt:')
print(len(absent_in_dataset))
# for r in absent_in_dataset:
#     print(r)

print('\nEnglish responses in crypto_dataset.txt absent in crypto_data.txt:')
print(len(absent_in_data))
# for r in absent_in_data:
#     print(r)


