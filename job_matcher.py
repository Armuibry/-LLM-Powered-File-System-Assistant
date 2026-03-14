"""
job_matcher.py — Job Matching Engine with Semantic Search and Hybrid Ranking

This module implements semantic search, hybrid matching, scoring, and ranking
for resume-job matching using the RAG system.
"""

import os
import re
import json
import argparse
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from collections import defaultdict

import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb

# Import our RAG system
from resume_rag import ResumeRAGSystem, VectorDatabase, EmbeddingGenerator

@dataclass
class JobMatch:
    """Represents a job match result."""
    candidate_name: str
    resume_path: str
    match_score: float
    matched_skills: List[str]
    relevant_excerpts: List[str]
    reasoning: str
    semantic_similarity: float
    keyword_score: float
    experience_years: int
    education: List[str]

class RequirementFilter:
    """Handles filtering based on must-have requirements."""
    
    def __init__(self):
        self.skill_patterns = {
            'programming': ['python', 'java', 'javascript', 'c++', 'c#', 'go', 'rust'],
            'web': ['react', 'angular', 'vue', 'html', 'css', 'node.js', 'express'],
            'data': ['sql', 'mongodb', 'postgresql', 'mysql', 'redis', 'elasticsearch'],
            'cloud': ['aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform'],
            'ml': ['machine learning', 'deep learning', 'tensorflow', 'pytorch', 'scikit-learn'],
            'tools': ['git', 'jenkins', 'ci/cd', 'jira', 'confluence']
        }
    
    def extract_requirements(self, job_description: str) -> Dict[str, Any]:
        """Extract requirements from job description."""
        jd_lower = job_description.lower()
        
        requirements = {
            'min_experience_years': 0,
            'required_skills': [],
            'preferred_skills': [],
            'education_level': None
        }
        
        # Extract experience requirements
        exp_patterns = [
            r'(\d+)\s*(?:\+|plus)?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)',
            r'(?:minimum|min|at least)\s+(\d+)\s*(?:years?|yrs?)',
            r'(\d+)\s*-\s*(\d+)\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)'
        ]
        
        for pattern in exp_patterns:
            match = re.search(pattern, jd_lower)
            if match:
                if len(match.groups()) == 2:
                    # Range like "3-5 years"
                    requirements['min_experience_years'] = int(match.group(1))
                else:
                    # Single number like "5+ years"
                    requirements['min_experience_years'] = int(match.group(1))
                break
        
        # Extract skills
        all_skills = []
        for category, skills in self.skill_patterns.items():
            for skill in skills:
                if skill in jd_lower:
                    all_skills.append(skill)
        
        # Distinguish between required and preferred skills
        required_keywords = ['required', 'must have', 'essential', 'need']
        preferred_keywords = ['preferred', 'nice to have', 'plus', 'bonus']
        
        sentences = re.split(r'[.!?]+', job_description)
        for sentence in sentences:
            sentence_lower = sentence.lower()
            found_skills = [skill for skill in all_skills if skill in sentence_lower]
            
            if any(keyword in sentence_lower for keyword in required_keywords):
                requirements['required_skills'].extend(found_skills)
            elif any(keyword in sentence_lower for keyword in preferred_keywords):
                requirements['preferred_skills'].extend(found_skills)
        
        # Remove duplicates
        requirements['required_skills'] = list(set(requirements['required_skills']))
        requirements['preferred_skills'] = list(set(requirements['preferred_skills']))
        
        # If no explicit required/preferred, put all in required
        if not requirements['required_skills'] and not requirements['preferred_skills']:
            requirements['required_skills'] = all_skills
        
        # Extract education requirements
        education_patterns = [
            r'(bachelor|b\.s\.|bs|undergraduate)',
            r'(master|m\.s\.|ms|graduate)',
            r'(ph\.?d\.?|doctorate|doctoral)',
            r'(mba)'
        ]
        
        for pattern in education_patterns:
            if re.search(pattern, jd_lower):
                requirements['education_level'] = pattern
                break
        
        return requirements
    
    def filter_candidates(self, candidates: List[Dict[str, Any]], requirements: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Filter candidates based on requirements."""
        filtered = []
        
        for candidate in candidates:
            # Check experience requirement
            if requirements['min_experience_years'] > 0:
                if candidate.get('experience_years', 0) < requirements['min_experience_years']:
                    continue
            
            # Check required skills - be more lenient
            if requirements['required_skills']:
                candidate_skills = [skill.lower() for skill in candidate.get('skills', [])]
                missing_skills = [skill for skill in requirements['required_skills'] 
                                if skill not in candidate_skills]
                # Only reject if missing more than 50% of required skills
                if len(missing_skills) > len(requirements['required_skills']) / 2:
                    continue
            
            # Check education requirement - be more lenient
            if requirements['education_level']:
                candidate_education = [edu.lower() for edu in candidate.get('education', [])]
                if not any(requirements['education_level'] in edu for edu in candidate_education):
                    # Don't reject for education, just warn
                    pass
            
            filtered.append(candidate)
        
        return filtered

class HybridSearchEngine:
    """Implements hybrid search combining semantic and keyword matching."""
    
    def __init__(self, rag_system: ResumeRAGSystem):
        self.rag_system = rag_system
        self.requirement_filter = RequirementFilter()
    
    def extract_keywords_from_jd(self, job_description: str) -> List[str]:
        """Extract important keywords from job description."""
        jd_lower = job_description.lower()
        
        # Common technical keywords
        technical_keywords = []
        for category, skills in self.requirement_filter.skill_patterns.items():
            technical_keywords.extend(skills)
        
        # Find keywords present in JD
        found_keywords = [skill for skill in technical_keywords if skill in jd_lower]
        
        # Also extract capitalized terms (potential technologies/tools)
        capitalized_terms = re.findall(r'\b[A-Z][a-zA-Z]+\b', job_description)
        found_keywords.extend([term.lower() for term in capitalized_terms if len(term) > 2])
        
        return list(set(found_keywords))
    
    def calculate_keyword_score(self, candidate_text: str, keywords: List[str]) -> float:
        """Calculate keyword matching score."""
        if not keywords:
            return 0.0
        
        text_lower = candidate_text.lower()
        matches = sum(1 for keyword in keywords if keyword in text_lower)
        return (matches / len(keywords)) * 100
    
    def search_candidates(self, job_description: str, top_k: int = 10) -> List[Dict[str, Any]]:
        """Perform hybrid search for candidates."""
        # Extract keywords
        keywords = self.extract_keywords_from_jd(job_description)
        
        # Semantic search
        semantic_results = self.rag_system.search_resumes(job_description, n_results=top_k * 2)
        
        # Group results by candidate
        candidate_groups = defaultdict(list)
        
        for i, (doc, metadata, distance) in enumerate(zip(
            semantic_results["results"]["documents"][0],
            semantic_results["results"]["metadatas"][0],
            semantic_results["results"]["distances"][0]
        )):
            candidate_name = metadata['candidate_name']
            candidate_groups[candidate_name].append({
                'document': doc,
                'metadata': metadata,
                'semantic_similarity': 1 - distance,
                'chunk_index': i
            })
        
        # Calculate scores for each candidate
        candidates = []
        for candidate_name, chunks in candidate_groups.items():
            # Combine all text for keyword scoring
            all_text = ' '.join(chunk['document'] for chunk in chunks)
            keyword_score = self.calculate_keyword_score(all_text, keywords)
            
            # Average semantic similarity
            avg_semantic = sum(chunk['semantic_similarity'] for chunk in chunks) / len(chunks)
            
            # Get candidate metadata
            first_chunk = chunks[0]['metadata']
            
            candidates.append({
                'candidate_name': candidate_name,
                'resume_path': first_chunk['resume_path'],
                'chunks': chunks,
                'all_text': all_text,
                'semantic_similarity': avg_semantic,
                'keyword_score': keyword_score,
                'skills': first_chunk.get('skills', []),
                'experience_years': first_chunk.get('experience_years', 0),
                'education': first_chunk.get('education', [])
            })
        
        # Filter by requirements
        requirements = self.requirement_filter.extract_requirements(job_description)
        filtered_candidates = self.requirement_filter.filter_candidates(candidates, requirements)
        
        return filtered_candidates

class ScoringEngine:
    """Handles scoring and ranking of candidates."""
    
    def __init__(self, semantic_weight: float = 0.7, keyword_weight: float = 0.3):
        self.semantic_weight = semantic_weight
        self.keyword_weight = keyword_weight
    
    def calculate_final_score(self, candidate: Dict[str, Any]) -> float:
        """Calculate final match score (0-100)."""
        semantic_score = candidate['semantic_similarity'] * 100
        keyword_score = candidate['keyword_score']
        
        # Weighted combination
        base_score = (semantic_score * self.semantic_weight + keyword_score * self.keyword_weight)
        
        # Bonus factors
        bonus = 0
        
        # Experience bonus (up to 10 points)
        exp_years = candidate.get('experience_years', 0)
        if exp_years >= 10:
            bonus += 10
        elif exp_years >= 5:
            bonus += 7
        elif exp_years >= 2:
            bonus += 4
        
        # Education bonus (up to 5 points)
        education = candidate.get('education', [])
        if any('PHD' in edu or 'PH.D' in edu for edu in education):
            bonus += 5
        elif any('MASTER' in edu or 'M.S' in edu for edu in education):
            bonus += 3
        elif any('BACHELOR' in edu or 'B.S' in edu for edu in education):
            bonus += 1
        
        final_score = min(100, base_score + bonus)
        return round(final_score, 1)
    
    def rank_candidates(self, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Rank candidates by final score."""
        for candidate in candidates:
            candidate['final_score'] = self.calculate_final_score(candidate)
        
        return sorted(candidates, key=lambda x: x['final_score'], reverse=True)

class ReasoningEngine:
    """Generates reasoning for matches."""
    
    def __init__(self):
        self.reasoning_templates = {
            'high_match': "Strong match with {similarity:.0f}% semantic similarity. {skill_match} {exp_match}",
            'medium_match': "Good match with {similarity:.0f}% semantic similarity. {skill_match} {exp_match}",
            'low_match': "Partial match with {similarity:.0f}% semantic similarity. {skill_match} {exp_match}"
        }
    
    def generate_reasoning(self, candidate: Dict[str, Any]) -> str:
        """Generate reasoning for a candidate match."""
        score = candidate['final_score']
        similarity = candidate['semantic_similarity'] * 100
        
        # Skill matching reasoning
        skills = candidate.get('skills', [])
        if len(skills) >= 5:
            skill_match = f"Has strong technical background with {len(skills)} skills including {', '.join(skills[:3])}."
        elif len(skills) >= 2:
            skill_match = f"Has relevant skills: {', '.join(skills)}."
        else:
            skill_match = "Limited skill information available."
        
        # Experience reasoning
        exp_years = candidate.get('experience_years', 0)
        if exp_years >= 5:
            exp_match = f"Extensive experience ({exp_years} years)."
        elif exp_years >= 2:
            exp_match = f"Relevant experience ({exp_years} years)."
        else:
            exp_match = "Limited experience information."
        
        # Choose template based on score
        if score >= 80:
            template = self.reasoning_templates['high_match']
        elif score >= 60:
            template = self.reasoning_templates['medium_match']
        else:
            template = self.reasoning_templates['low_match']
        
        return template.format(
            similarity=similarity,
            skill_match=skill_match,
            exp_match=exp_match
        )
    
    def extract_relevant_excerpts(self, candidate: Dict[str, Any], max_excerpts: int = 3) -> List[str]:
        """Extract most relevant excerpts from candidate chunks."""
        chunks = candidate['chunks']
        
        # Sort chunks by semantic similarity
        sorted_chunks = sorted(chunks, key=lambda x: x['semantic_similarity'], reverse=True)
        
        excerpts = []
        for chunk in sorted_chunks[:max_excerpts]:
            excerpt = chunk['document']
            # Truncate long excerpts
            if len(excerpt) > 200:
                excerpt = excerpt[:200] + "..."
            excerpts.append(excerpt)
        
        return excerpts

class JobMatcher:
    """Main job matching engine."""
    
    def __init__(self, resumes_dir: str = "resumes"):
        self.rag_system = ResumeRAGSystem(resumes_dir)
        self.hybrid_search = HybridSearchEngine(self.rag_system)
        self.scoring_engine = ScoringEngine()
        self.reasoning_engine = ReasoningEngine()
    
    def match_job(self, job_description: str, top_k: int = 10) -> Dict[str, Any]:
        """Find best matching candidates for a job description."""
        # Search candidates
        candidates = self.hybrid_search.search_candidates(job_description, top_k)
        
        # Rank candidates
        ranked_candidates = self.scoring_engine.rank_candidates(candidates)
        
        # Generate final results
        top_matches = []
        for candidate in ranked_candidates[:top_k]:
            match = JobMatch(
                candidate_name=candidate['candidate_name'],
                resume_path=candidate['resume_path'],
                match_score=candidate['final_score'],
                matched_skills=candidate.get('skills', []),
                relevant_excerpts=self.reasoning_engine.extract_relevant_excerpts(candidate),
                reasoning=self.reasoning_engine.generate_reasoning(candidate),
                semantic_similarity=candidate['semantic_similarity'],
                keyword_score=candidate['keyword_score'],
                experience_years=candidate.get('experience_years', 0),
                education=candidate.get('education', [])
            )
            top_matches.append(match)
        
        return {
            "job_description": job_description,
            "top_matches": [
                {
                    "candidate_name": match.candidate_name,
                    "resume_path": match.resume_path,
                    "match_score": match.match_score,
                    "matched_skills": match.matched_skills,
                    "relevant_excerpts": match.relevant_excerpts,
                    "reasoning": match.reasoning
                }
                for match in top_matches
            ],
            "total_candidates_found": len(candidates),
            "requirements_met": len(candidates) >= top_k
        }

def main():
    """Command-line interface for job matching."""
    parser = argparse.ArgumentParser(description="Match resumes to job descriptions")
    parser.add_argument("job_description", help="Job description text or path to file containing JD")
    parser.add_argument("-k", "--top-k", type=int, default=10, help="Number of top matches to return")
    parser.add_argument("-f", "--file", action="store_true", help="Treat job_description as file path")
    parser.add_argument("-o", "--output", help="Output file path (default: stdout)")
    parser.add_argument("--process", action="store_true", help="Process resumes before matching")
    
    args = parser.parse_args()
    
    # Initialize job matcher
    matcher = JobMatcher()
    
    # Process resumes if requested
    if args.process:
        print("Processing resumes...")
        result = matcher.rag_system.process_and_store_resumes()
        if not result.get("success"):
            print(f"Error processing resumes: {result.get('error')}")
            return
        print(f"Processed {result['resumes_processed']} resumes with {result['chunks_generated']} chunks")
    
    # Load job description
    if args.file:
        try:
            with open(args.job_description, 'r', encoding='utf-8') as f:
                job_description = f.read()
        except FileNotFoundError:
            print(f"Job description file not found: {args.job_description}")
            return
    else:
        job_description = args.job_description
    
    # Perform matching
    print(f"Matching candidates for job description...")
    results = matcher.match_job(job_description, args.top_k)
    
    # Output results
    if args.output:
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {args.output}")
    else:
        print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
