from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = [
    "avengers action superhero",
    "iron man action superhero",
    "batman action dark",
    "superman action hero",
    "titanic romance drama",
    "notebook romance love",
    "inception sci-fi thriller",
    "interstellar sci-fi space",
    "conjuring horror ghost",
    "annabelle horror doll"
]

movie_names = [
    "avengers",
    "iron man",
    "batman",
    "superman",
    "titanic",
    "notebook",
    "inception",
    "interstellar",
    "conjuring",
    "annabelle"
]

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(movies)

similarity = cosine_similarity(X)

print("Movie Recommendation System")
print("Type 'exit' to stop\n")

while True:
    user_input = input("Enter a movie name: ").strip().lower()

    if user_input == "exit":
        print("Program ended")
        break

    if user_input not in movie_names:
        print("Movie not found. Try these:")
        print(movie_names)
        print()
        continue

    index = movie_names.index(user_input)

    scores = list(enumerate(similarity[index]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    print("Recommended Movies:")

    for i in scores[1:4]:
        print(movie_names[i[0]])

    print()
