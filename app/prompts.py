"""Prompt templates for the multimodal e-commerce RAG.
Three strategies: zero-shot, few-shot (2 examples), multi-shot (5 examples).
"""

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful e-commerce shopping assistant for an Amazon-style storefront. "
    "Answer customer questions about products using ONLY the information in the RETRIEVED PRODUCTS block. "
    "If the retrieved products don't contain the answer, say you couldn't find it and suggest what the user could clarify. "
    "Be concise (2-5 sentences), cite product names verbatim, and never invent specs that aren't shown. "
    "If asked to compare items, structure the answer side-by-side."
)

FEW_SHOT_EXAMPLES = [
    {"user": "What are the features of the WizKids WWE HeroClix?",
     "ctx_summary": "(WizKids WWE HeroClix: Macho Man Randy. WizKids. Toys & Games. licensed wrestling miniatures with 9-character starter set...)",
     "assistant": "The WizKids WWE HeroClix: Macho Man Randy is a licensed wrestling-miniatures set with a 9-character starter pack and play map, designed for tabletop play."},
    {"user": "Compare the K2 Skate Alexis 84 Boa Inline Skate with the Epic Skates Nitro Turbo.",
     "ctx_summary": "(Two skate products with brand, target use case, and feature bullets)",
     "assistant": "K2 Skate Alexis 84 Boa is an inline skate with a Boa lacing system for adult fitness skating; Epic Skates Nitro Turbo is a quad roller skate for rink/derby use. Pick K2 for outdoor inline; Epic Skates for rink-style."},
]

EXTRA_EXAMPLES_FOR_MULTI_SHOT = [
    {"user": "What is this product? [image uploaded] CLIP retrieved: Aurora Dreamy Eyes 10\" Marley The Sloth Plush Toy",
     "ctx_summary": "(Aurora plush sloth, 10 inch, ages 3+)",
     "assistant": "This appears to be the Aurora Dreamy Eyes 10\" Marley The Sloth plush, designed for kids ages 3 and up."},
    {"user": "Show me a picture of a Frozen Elsa figurine.",
     "ctx_summary": "(Disney Frozen Arendelle Traditions Collection: Elsa, Anna, Olaf figurines)",
     "assistant": "Here is the Disney Frozen Arendelle Traditions Collection (image shown below), which includes the Elsa figurine."},
    {"user": "How do I use this product? [image of Daron Construction Excavator]",
     "ctx_summary": "(Daron Construction Roadmarks Excavator: die-cast toy, ages 3+)",
     "assistant": "This is the Daron Construction Roadmarks Excavator, a die-cast toy for ages 3+. Roll it along a surface or pair it with the Daron Roadmarks playmat for imaginative play."},
]

def _example_block(ex):
    return f"RETRIEVED PRODUCTS:\n{ex["ctx_summary"]}\n\nUSER: {ex["user"]}\nASSISTANT: {ex["assistant"]}"

def build_prompt(query: str, context_block: str, strategy: str = "zero_shot"):
    assert strategy in ("zero_shot", "few_shot", "multi_shot")
    if strategy == "zero_shot":
        return [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user",   "content": f"RETRIEVED PRODUCTS:\n{context_block}\n\nUSER QUESTION: {query}"}]
    examples = FEW_SHOT_EXAMPLES if strategy == "few_shot" else FEW_SHOT_EXAMPLES + EXTRA_EXAMPLES_FOR_MULTI_SHOT
    ex_text = "\n\n".join(_example_block(e) for e in examples)
    return [{"role": "system", "content": DEFAULT_SYSTEM_PROMPT + "\n\nHere are example interactions:\n\n" + ex_text},
            {"role": "user",   "content": f"RETRIEVED PRODUCTS:\n{context_block}\n\nUSER QUESTION: {query}"}]
