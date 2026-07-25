from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    "math_translator",
    max_seq_length=512,
    load_in_4bit=True,
)

messages = [
    {
        "role": "system",
        "content": "Translate mathematical questions into Math IR tags."
    },
    {
        "role": "user",
        "content":
        "Context:\n"
        "On considère la suite Un définie par U0=1.\n\n"
        "Question:\n"
        "Montrer que la suite est croissante."
    }
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)

inputs = tokenizer(
    text,
    return_tensors="pt"
).to("cuda")

outputs = model.generate(
    **inputs,
    max_new_tokens=20,
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
