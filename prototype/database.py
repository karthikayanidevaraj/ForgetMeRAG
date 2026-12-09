
import sqlite3

# Name of our SQLite database file
DATABASE = "forgetmerag.db"


# STEP 1: Create the database and tables
def create_database():
    connection = sqlite3.connect(DATABASE)
    cursor = connection.cursor()

    # Store users
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            user_id INTEGER PRIMARY KEY,
            username TEXT NOT NULL
        )
    """)

    # Store documents and their owners
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS documents (
            document_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            content TEXT NOT NULL,
            FOREIGN KEY (user_id)
                REFERENCES users(user_id)
        )
    """)

    # Store chunks and their original document IDs
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS chunks (
            chunk_id INTEGER PRIMARY KEY,
            document_id INTEGER NOT NULL,
            content TEXT NOT NULL,
            FOREIGN KEY (document_id)
                REFERENCES documents(document_id)
        )
    """)

    connection.commit()
    connection.close()

    print("ForgetMeRAG database created!")


# STEP 2: Add a new user
def add_user(username):
    connection = sqlite3.connect(DATABASE)
    cursor = connection.cursor()

    cursor.execute(
        "INSERT INTO users (username) VALUES (?)",
        (username,)
    )

    user_id = cursor.lastrowid

    connection.commit()
    connection.close()

    return user_id


# STEP 3: Add a document belonging to a user
def add_document(user_id, content):
    connection = sqlite3.connect(DATABASE)
    cursor = connection.cursor()

    cursor.execute(
        """
        INSERT INTO documents (user_id, content)
        VALUES (?, ?)
        """,
        (user_id, content)
    )

    document_id = cursor.lastrowid

    connection.commit()
    connection.close()

    return document_id


# STEP 4: Split a document into smaller chunks
def split_into_chunks(text, chunk_size=10):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    return chunks


# STEP 5: Store chunks linked to their original document
def add_chunks(document_id, content):
    chunks = split_into_chunks(content)

    connection = sqlite3.connect(DATABASE)
    cursor = connection.cursor()

    for chunk in chunks:
        cursor.execute(
            """
            INSERT INTO chunks (document_id, content)
            VALUES (?, ?)
            """,
            (document_id, chunk)
        )

    connection.commit()
    connection.close()

    return len(chunks)


# STEP 6: Run a small test
if __name__ == "__main__":
    create_database()

    # Create two users
    user1 = add_user("Student1")
    user2 = add_user("Student2")

    # Create example document content
    content1 = (
        "I am studying Data Science at Boston University. "
        "I enjoy learning Python and working on privacy projects. "
        "My current project is about deleting information from RAG systems."
    )

    content2 = (
        "Student2 is studying Computer Science. "
        "Student2 enjoys software engineering and databases."
    )

    # Store documents under the correct users
    doc1 = add_document(user1, content1)
    doc2 = add_document(user2, content2)

    # Split and store chunks for both documents
    chunks1 = add_chunks(doc1, content1)
    chunks2 = add_chunks(doc2, content2)

    # Display results
    print("Created users:", user1, user2)
    print("Created documents:", doc1, doc2)
    print("Chunks created for Document", doc1, ":", chunks1)
    print("Chunks created for Document", doc2, ":", chunks2)

    print("Document ownership and chunking completed!")
