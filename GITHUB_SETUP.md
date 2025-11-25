# Connecting to Your GitHub Repository

Follow these steps to connect your `pi-fog` project to your own GitHub repository.

## Step 1: Create a GitHub Repository

1. Go to [GitHub](https://github.com) and sign in
2. Click the "+" icon in the top right and select "New repository"
3. Name your repository (e.g., `pi-fog`)
4. Choose whether it should be public or private
5. **Do NOT** initialize with README, .gitignore, or license (we already have these)
6. Click "Create repository"

## Step 2: Initialize Git in Your Project (if not already done)

On your Raspberry Pi or local machine where you have the `pi-fog` project:

```bash
cd ~/pi-fog

# Initialize git repository (if not already initialized)
git init

# Check git status
git status
```

## Step 3: Add All Files to Git

```bash
# Add all files
git add .

# Check what will be committed
git status
```

## Step 4: Create Your First Commit

```bash
git commit -m "Initial commit: Raspberry Pi camera with MediaPipe pose estimation"
```

## Step 5: Connect to Your GitHub Repository

Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your actual GitHub username and repository name:

```bash
# Add your GitHub repository as remote origin
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git

# Verify the remote was added
git remote -v
```

If you prefer SSH (requires SSH keys set up):
```bash
git remote add origin git@github.com:YOUR_USERNAME/YOUR_REPO_NAME.git
```

## Step 6: Push to GitHub

```bash
# Push to GitHub (main branch)
git branch -M main
git push -u origin main
```

If this is your first time pushing, GitHub may ask for authentication:
- **HTTPS**: You'll need a Personal Access Token (not your password)
  - Create one at: GitHub Settings > Developer settings > Personal access tokens > Tokens (classic)
  - Give it `repo` permissions
- **SSH**: Make sure your SSH key is added to GitHub

## Step 7: Verify

Check your GitHub repository in a browser - you should see all your files!

## Future Updates

To push future changes:

```bash
git add .
git commit -m "Description of your changes"
git push
```

## Pulling Changes

If you have the project on multiple machines:

```bash
git pull origin main
```

## Common Commands

```bash
# Check status
git status

# See commit history
git log

# See remote repositories
git remote -v

# Update remote URL (if needed)
git remote set-url origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

## Troubleshooting

### If you get "remote origin already exists":
```bash
# Remove existing remote
git remote remove origin

# Add your remote again
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
```

### If you need to force push (use with caution):
```bash
git push -u origin main --force
```

### If authentication fails:
- For HTTPS: Use a Personal Access Token instead of password
- For SSH: Ensure your SSH key is added to GitHub (Settings > SSH and GPG keys)

