#!/bin/bash
# Backup the current repository
echo "Creating a backup of the repository..."
cp -r . ../repository-backup

# Remove the existing .git directory
echo "Removing existing .git directory..."
rm -rf .git

# Initialize a new Git repository
echo "Initializing a new Git repository..."
git init

# Verify or set Git user configuration
echo "Checking Git user configuration..."
git config user.name || { echo "Git user.name not set. Setting to default..."; git config --global user.name "Your Name"; }
git config user.email || { echo "Git user.email not set. Setting to default..."; git config --global user.email "your.email@example.com"; }

# Add all current files
echo "Adding all current files..."
git add .

# Create a new initial commit
echo "Creating new initial commit..."
git commit -m "Initial commit with current repository state"

# Optionally, add the remote repository and push (uncomment and update the remote URL)
# echo "Adding remote repository..."
# git remote add origin <remote-repository-url>
# echo "Pushing to remote repository..."
# git push --force origin main

echo "Git history cleaned successfully. Current state preserved in new initial commit."