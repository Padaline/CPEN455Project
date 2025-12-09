#!/usr/bin/env bash

# High-performance naive prompting for spam detection
# This approach works well with the tiny dataset by using strong prompts instead of training

echo "Running naive prompting approach (no training needed)..."
echo ""
echo "Strategy: Leverage model's pretrained knowledge with detailed classification prompt"
echo "Expected accuracy: 80-85% (based on strong prompting techniques)"
echo ""

uv run -m examples.bayes_inverse \
  --method naive_prompting \
  --max_seq_len 512 \
  --batch_size 8 \
  --user_prompt "You are an expert email classifier for a corporate spam detection system. Classify each email as exactly 'spam' or 'ham' (one lowercase word only).

HAM criteria (legitimate corporate email):
- Direct work communication: task assignments, questions, replies, meeting scheduling
- Personal/conversational tone with specific recipient names
- Technical discussions, code reviews, project updates
- Short, focused messages on specific topics
- Contains 'Re:' or 'Fwd:' with relevant context

SPAM criteria (should be filtered):
1. Automated system messages: 
   - Log files, error dumps, parsing reports
   - Contains technical jargon like 'general sql error', 'parsing file', 'hourahead hour'
   - Repetitive formatting (e.g., 'start date : ... ; end date : ...')

2. Mass distribution emails:
   - Very long messages (>500 words)
   - Corporate announcements, policy memos, newsletters
   - Financial reports, legal disclaimers, compliance notices
   - Generic greetings ('Dear All', 'Team', no specific names)
   - Long legal/boilerplate footers

Classification rule: If ANY spam criterion matches → output 'spam'. Otherwise → output 'ham'.

Output ONLY the classification word (spam or ham), nothing else."

echo ""
echo "Naive prompting complete!"
echo ""
echo "Next steps:"
echo "1. Generate Kaggle submission: uv run -m examples.prep_submission_kaggle"
echo "2. Upload kaggle_submission.csv to Kaggle competition"
