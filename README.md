# 关于chatbot的说明

截至2025年8月25号，这个chatbot已经基本具备对用户在OTC Trading中的常见问题进行意图识别和分类并进行回答的功能，主要机制是基于“两级BERT意图识别+LLM生成”实现的，并且可以自动识别用户使用的是简中/繁中/英文语言后选择对应的语言进行回答。总体来说，实现了以下功能：
- 历史记忆和重构问题【在某些情境下针对用户连续提问中语义不清和指代不明的情况会对当前问题进行重构，例一：问题一：“比特币是什么”，问题二：“它安全吗”，问题二会被重构为“比特币安全吗”，例二：问题一：“冷钱包是什么”，问题二：“可以买一个吗”，问题二会被重构为“可以买一个冷钱包吗”】
- 语言检测【对用户使用的语言进行检测，并选择对应的语言进行回复】
- 意图识别和分类【帮助大模型更好地理解用户意图，更精准地回答用户的问题】



## 标注数据集具体内容介绍
- 数据一： C:\Users\admin\OneDrive\Desktop\cryptocs\data.txt 是我收集的近一个月的WhatsApp账号上和用户的真实对话记录
- 数据二： C:\Users\admin\OneDrive\Desktop\cryptocs\crypto_expert\bert_finetuned_A\data\classified_message.jsonl是对数据一进行四分类意图标注后的数据（0：OTC Trading中常见的用户问题， 1：预约、汇率等问题， 2： 不相关问题， 3： 加密货币的一些基础问题）
- 数据三： C:\Users\admin\OneDrive\Desktop\cryptocs\crypto_expert\bert_finetuned_B\30_class_classification_results.json是对数据二中0类和1类数据进行更细粒度分类意图标注后的数据
（
original_label = 0 (类别0-25):
   - 0类：phone call
   - 1类：USDT Cleanliness Verification
   - 2类：USDT Source Verification
   - 3类：Stablecoin Ordinance Impact
   - 4类：Wallet Seed Phrase Management
   - 5类：Tainted USDT Handling
   - 6类：Crypto Interest
   - 7类：Wallet Transfer Guidance
   - 8类：Account Opening Procedure
   - 9类：Wallet Type Comparison
   - 10类：24-hour Store Address
   - 11类：Branch Locations and Operating Hours
   - 12类：Purchase Limit Clarification
   - 13类：Minimum Deposit Clarification
   - 14类：Specific Coin Availability
   - 15类：Transaction Fee
   - 16类：Cryptocurrency Transaction Inquiry
   - 17类：Deposit Source Clarification
   - 18类：Deposit and Withdrawal Services
   - 19类：Online Bank Transfer Inquiry
   - 20类：Trading Process
   - 21类：Wallet Setup
   - 22类：Payment Inquiry
   - 23类：Group Chat
   - 24类：Cold Wallet Type&Price
   - 25类：Network Support

   original_label = 1 (类别26-29):
   - 26类：Rate Inquiry
   - 27类：Exchange Details
   - 28类：Reservation Requirement
   - 29类：Make a Reservation
   ）
- 数据四：C:\Users\admin\OneDrive\Desktop\cryptocs\crypto_expert\data\crypto_data.txt是上述数据三中0-29类数据问题的对应的答案


## 实现原理和流程
- 语言检测
- 【可选】基于历史对问题进行重构（首先会检测用户当前的问题是否存在指代不明的情况，如果有，会自动调动Gemma3模型基于history对当前的问题进行重构，再把重构后的问题传入后面的分类流程当中进行处理，如果没有则跳过这一步直接进入后面的流程）
- BERT-A对用户问题进行意图识别一级分类（0-3类）
- BERT-B只对一级分类后的0和1类数据进行意图识别二级分类（0-29类），使用上述数据训练微调后的bert模型可以实现高准确度的意图分类，然后调用数据四里面的问答对来进行回答
- 一级分类中的2类数据（不相关问题）统一回复“感谢您的咨询” 【不需要经过BERT-B分类】
- 一级分类中的3类数据（加密货币基础问题）fallback到使用gemma3进行回复，这一部分通常需要思考较长时间，20s~40s 【不需要经过BERT-B分类】

用户输入问题
      │
      ▼
语言检测
      │
      ▼
【可选】历史重构（Gemma3模型，指代不明时触发）
      │
      ▼
一级意图识别（BERT-A，分为0-3类）
      │
      ├─► 0/1类 → 二级意图识别（BERT-B，0-29类）→ 查找问答对 → 回复
      │
      ├─► 2类（不相关问题）→ 统一回复“感谢您的咨询”
      │
      └─► 3类（加密货币基础问题）→ fallback到Gemma3生成回复（20~40秒）


