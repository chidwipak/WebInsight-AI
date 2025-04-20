#!/usr/bin/env python3
"""
WebInsight-AI: Functionality Test Suite
========================================
Test script to verify all core components are working correctly.

Author: Chidwipak Kuppani
Developed: April 2025
"""

import os
from dotenv import load_dotenv
from utils import extract_website_content, split_text_into_chunks, create_vectorstore

# Load environment variables
load_dotenv()

print("🧪 WebInsight-AI - Component Testing")
print("=" * 50)

# Test 1: API Key Configuration
print("\n📌 Test 1: API Key Configuration")
api_key = os.getenv("GOOGLE_API_KEY")
if api_key:
    print("✅ Google API Key found")
    print(f"   Key prefix: {api_key[:10]}...")
else:
    print("❌ Google API Key not found - check .env file")

# Test 2: Website Content Extraction
test_url = "https://en.wikipedia.org/wiki/Artificial_intelligence"
print(f"\n📌 Test 2: Website Content Extraction")
print(f"   Testing URL: {test_url}")

try:
    content = extract_website_content(test_url)
    if content:
        print(f"✅ Content extracted successfully")
        print(f"   Total characters: {len(content)}")
        print(f"   Preview: {content[:150]}...")
        
        # Test 3: Text Chunking
        print("\n📌 Test 3: Text Chunking")
        chunks = split_text_into_chunks(content)
        print(f"✅ Created {len(chunks)} text chunks")
        print(f"   Average chunk size: {sum(len(c) for c in chunks) // len(chunks)} chars")
        
        if chunks:
            # Test 4: Vector Store Creation
            print("\n📌 Test 4: Vector Store Creation")
            vectorstore = create_vectorstore(chunks)
            print("✅ FAISS vector store created successfully")
            
            # Test 5: Similarity Search
            print("\n📌 Test 5: Similarity Search")
            test_query = "What is artificial intelligence?"
            results = vectorstore.similarity_search(test_query, k=2)
            print(f"✅ Similarity search working - found {len(results)} relevant chunks")
            
    else:
        print("❌ No content extracted from URL")
        
except Exception as e:
    print(f"❌ Error during testing: {e}")

print("\n" + "=" * 50)
print("🎯 All tests completed!")
print("   Run 'streamlit run app.py' to start the application")
