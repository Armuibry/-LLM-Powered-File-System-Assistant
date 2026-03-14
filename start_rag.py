"""
start_rag.py — Quick start commands for RAG-based resume matching system

Usage:
    python start_rag.py setup          # Process resumes and create vector database
    python start_rag.py match "<JD>"    # Find matching candidates
    python start_rag.py help           # Show available commands
"""

import sys
import json
import argparse
from pathlib import Path

from resume_rag import ResumeRAGSystem
from job_matcher import JobMatcher

def setup_rag_system():
    """Setup: Process resumes and create vector database."""
    print("🚀 Setting up RAG system...")
    print("Processing resumes and creating vector database...")
    
    try:
        rag_system = ResumeRAGSystem()
        result = rag_system.process_and_store_resumes()
        
        if result.get("success"):
            print(f"Setup complete!")
            print(f"   Processed {result['resumes_processed']} resumes")
            print(f"   Generated {result['chunks_generated']} chunks")
            print(f"   Stored in vector database")
        else:
            print(f"Setup failed: {result.get('error')}")
            return False
            
    except Exception as e:
        print(f"Error during setup: {e}")
        return False
    
    return True

def match_candidates(job_description, top_k=10, output_file=None):
    """Match: Find candidates for job description."""
    print(f"🔍 Finding top {top_k} candidates...")
    
    try:
        matcher = JobMatcher()
        results = matcher.match_job(job_description, top_k)
        
        # Display results
        print(f"\nFound {results['total_candidates_found']} matching candidates")
        print(f"Top {len(results['top_matches'])} matches:")
        
        for i, match in enumerate(results['top_matches'], 1):
            print(f"\n{i}. {match['candidate_name']} (Score: {match['match_score']})")
            print(f"   {Path(match['resume_path']).name}")
            print(f"   Skills: {', '.join(match['matched_skills'][:5])}")
            print(f"   {match['reasoning']}")
        
        # Save to file if requested
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to: {output_file}")
            
    except Exception as e:
        print(f"Error during matching: {e}")
        return False
    
    return True

def show_help():
    """Show help information."""
    print("""
🎯 RAG Resume Matching System - Quick Start Commands

📦 SETUP (run once):
    python start_rag.py setup
    → Process all resumes and create vector database

🔍 MATCHING:
    python start_rag.py match "job description"
    → Find matching candidates

    python start_rag.py match "Python developer" -k 5
    → Get top 5 matches

    python start_rag.py match "job description" -o results.json
    → Save results to file

📋 EXAMPLES:
    python start_rag.py setup
    python start_rag.py match "Senior Python developer with AWS experience"
    python start_rag.py match "Data Scientist with ML experience" -k 3 -o matches.json

⚙️  OPTIONS:
    -k, --top-k     Number of matches to return (default: 10)
    -o, --output    Save results to JSON file
    -h, --help       Show this help message
    """)

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="RAG Resume Matching System - Quick Start",
        add_help=False
    )
    
    parser.add_argument('command', choices=['setup', 'match', 'help'], 
                       help='Command to run')
    parser.add_argument('job_description', nargs='?', 
                       help='Job description (required for match command)')
    parser.add_argument('-k', '--top-k', type=int, default=10,
                       help='Number of top matches to return (default: 10)')
    parser.add_argument('-o', '--output', help='Output file path')
    parser.add_argument('-h', '--help', action='store_true', help='Show help')
    
    args = parser.parse_args()
    
    if args.help or args.command == 'help':
        show_help()
        return
    
    if args.command == 'setup':
        success = setup_rag_system()
        sys.exit(0 if success else 1)
        
    elif args.command == 'match':
        if not args.job_description:
            print("Job description is required for match command")
            print("   Usage: python start_rag.py match \"job description\"")
            sys.exit(1)
        
        success = match_candidates(
            args.job_description, 
            args.top_k, 
            args.output
        )
        sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()
