# tech_stack_recommender.py
# No external libraries needed — pure Python

import math

# ─────────────────────────────────────────
# DATASET
# ─────────────────────────────────────────
job_roles = {
    "Frontend Developer":    ["html", "css", "javascript", "react", "typescript", "ui", "responsive"],
    "Backend Developer":     ["python", "java", "nodejs", "sql", "rest", "api", "databases", "server"],
    "Full Stack Developer":  ["html", "css", "javascript", "react", "nodejs", "python", "sql", "mongodb"],
    "Data Scientist":        ["python", "machine_learning", "statistics", "pandas", "numpy", "sql", "data_analysis"],
    "ML Engineer":           ["python", "tensorflow", "pytorch", "deep_learning", "neural_networks", "algorithms"],
    "DevOps Engineer":       ["aws", "docker", "kubernetes", "linux", "ci_cd", "git", "automation", "cloud"],
    "Cloud Architect":       ["aws", "azure", "cloud", "infrastructure", "networking", "security", "devops"],
    "Cybersecurity Analyst": ["networking", "security", "linux", "firewalls", "ethical_hacking", "encryption"],
    "Mobile Developer":      ["android", "ios", "flutter", "react_native", "java", "swift", "mobile"],
    "Database Administrator":["sql", "mysql", "postgresql", "mongodb", "database", "optimization", "backup"],
}

# ─────────────────────────────────────────
# STEP 1: INGESTION
# ─────────────────────────────────────────
print("=" * 50)
print("   TECH STACK RECOMMENDER — DecodeLabs P3")
print("=" * 50)
print("\nEnter at least 3 skills (comma separated)")
print("Example: python, docker, aws\n")

user_input = input("Your skills: ")
user_skills = [s.strip().lower().replace(" ", "_") for s in user_input.split(",")]

if len(user_skills) < 3:
    print("\nPlease enter at least 3 skills.")
    exit()

# ─────────────────────────────────────────
# BUILD VOCABULARY
# All unique terms across all roles + user
# ─────────────────────────────────────────
vocabulary = set(user_skills)
for skills in job_roles.values():
    vocabulary.update(skills)
vocabulary = sorted(list(vocabulary))

# ─────────────────────────────────────────
# TF-IDF FUNCTIONS
# ─────────────────────────────────────────
def compute_tf(skill_list):
    tf = {}
    total = len(skill_list)
    for skill in skill_list:
        tf[skill] = tf.get(skill, 0) + 1
    for skill in tf:
        tf[skill] = tf[skill] / total
    return tf

def compute_idf(all_documents):
    total_docs = len(all_documents)
    idf = {}
    for term in vocabulary:
        count = sum(1 for doc in all_documents if term in doc)
        if count > 0:
            idf[term] = math.log(total_docs / count)
        else:
            idf[term] = 0
    return idf

def compute_tfidf_vector(skill_list, idf):
    tf = compute_tf(skill_list)
    vector = []
    for term in vocabulary:
        tfidf_val = tf.get(term, 0) * idf.get(term, 0)
        vector.append(tfidf_val)
    return vector

# ─────────────────────────────────────────
# COSINE SIMILARITY FUNCTION
# ─────────────────────────────────────────
def cosine_similarity(vec_a, vec_b):
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.sqrt(sum(a ** 2 for a in vec_a))
    mag_b = math.sqrt(sum(b ** 2 for b in vec_b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot_product / (mag_a * mag_b)

# ─────────────────────────────────────────
# STEP 2: SCORING
# ─────────────────────────────────────────
all_documents = [user_skills] + list(job_roles.values())
idf = compute_idf(all_documents)

user_vector = compute_tfidf_vector(user_skills, idf)

scores = []
for role_name, role_skills in job_roles.items():
    role_vector = compute_tfidf_vector(role_skills, idf)
    score = cosine_similarity(user_vector, role_vector)
    scores.append((role_name, score))

# ─────────────────────────────────────────
# STEP 3 & 4: SORT + FILTER TOP 3
# ─────────────────────────────────────────
scores.sort(key=lambda x: x[1], reverse=True)
top_3 = scores[:3]

# ─────────────────────────────────────────
# OUTPUT
# ─────────────────────────────────────────
print(f"\nSkills entered: {', '.join(user_skills)}")
print("\nTop 3 Recommended Job Roles:\n")

for rank, (role, score) in enumerate(top_3, start=1):
    bar = "█" * int(score * 40)
    print(f"  {rank}. {role}")
    print(f"     Match Score : {score:.4f}  {bar}")
    print()

if top_3[0][1] == 0.0:
    print("No match found. Try entering more specific or relevant skills.")