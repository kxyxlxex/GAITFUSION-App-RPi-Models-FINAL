# Linking Your Raspberry Pi to GitHub

This guide shows you how to connect your Raspberry Pi to your GitHub repository so you can pull/push changes directly from the Pi.

## Prerequisites

- Your Raspberry Pi must be set up and connected to the internet
- You have a GitHub account and repository already created (e.g., `https://github.com/kxyxlxex/pi-fog`)
- Git is installed on your Pi (usually pre-installed, or run: `sudo apt-get install git`)

## Method 1: Clone the Repository (Recommended for Fresh Setup)

If you're setting up the Pi-fog project on your Raspberry Pi for the first time:

### 1. Clone the repository

```bash
cd ~
git clone https://github.com/kxyxlxex/pi-fog.git
cd pi-fog
```

### 2. Configure Git (if not already done)

```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### 3. Run the setup

```bash
chmod +x setup.sh
./setup.sh
```

### 4. Verify connection

```bash
git remote -v
```

You should see:
```
origin  https://github.com/kxyxlxex/pi-fog.git (fetch)
origin  https://github.com/kxyxlxex/pi-fog.git (push)
```

## Method 2: Connect Existing Local Directory to GitHub

If you already have the pi-fog directory on your Pi and want to connect it:

### 1. Navigate to your project directory

```bash
cd ~/pi-fog
```

### 2. Initialize git (if not already done)

```bash
git init
```

### 3. Add the remote repository

Replace `kxyxlxex` and `pi-fog` with your actual GitHub username and repository name:

```bash
git remote add origin https://github.com/kxyxlxex/pi-fog.git
```

### 4. Verify the remote was added

```bash
git remote -v
```

### 5. Pull the latest changes

```bash
git pull origin main --allow-unrelated-histories
```

Or if you want to reset to match GitHub exactly (⚠️ **WARNING: This overwrites local changes**):

```bash
git fetch origin
git reset --hard origin/main
```

## Authentication Methods

### Option A: HTTPS with Personal Access Token (Easiest)

GitHub no longer accepts passwords. You'll need a Personal Access Token:

1. **Create a Personal Access Token on GitHub:**
   - Go to: GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
   - Click "Generate new token (classic)"
   - Give it a name like "Pi Fog Raspberry Pi"
   - Select scope: `repo` (full control of private repositories)
   - Click "Generate token"
   - **Copy the token immediately** (you won't see it again!)

2. **Use the token when pushing:**
   - When you run `git push`, it will ask for username and password
   - Username: Your GitHub username
   - Password: Paste your Personal Access Token (not your GitHub password)

3. **Save credentials (optional, for convenience):**
   ```bash
   git config --global credential.helper store
   ```
   This will save your credentials so you don't have to enter them every time.

### Option B: SSH Keys (More Secure, Recommended)

1. **Generate an SSH key on your Pi:**
   ```bash
   ssh-keygen -t ed25519 -C "your.email@example.com"
   ```
   - Press Enter to accept default location (`~/.ssh/id_ed25519`)
   - Optionally set a passphrase (recommended)

2. **Display your public key:**
   ```bash
   cat ~/.ssh/id_ed25519.pub
   ```
   Copy the entire output.

3. **Add the key to GitHub:**
   - Go to: GitHub → Settings → SSH and GPG keys
   - Click "New SSH key"
   - Title: "Raspberry Pi"
   - Key: Paste the public key you copied
   - Click "Add SSH key"

4. **Test the connection:**
   ```bash
   ssh -T git@github.com
   ```
   You should see: "Hi kxyxlxex! You've successfully authenticated..."

5. **Change the remote URL to use SSH:**
   ```bash
   git remote set-url origin git@github.com:kxyxlxex/pi-fog.git
   ```

## Daily Usage

### Pull latest changes (from your Mac or other machines)

```bash
cd ~/pi-fog
git pull origin main
```

### Make changes and push from Pi

```bash
cd ~/pi-fog
# Make your changes...

# Stage changes
git add .

# Commit
git commit -m "Description of your changes"

# Push to GitHub
git push origin main
```

### Check status

```bash
git status
```

## Troubleshooting

### "Permission denied" error
- Check your authentication method (token or SSH key)
- For HTTPS: Verify your Personal Access Token is correct
- For SSH: Make sure you added the public key to GitHub

### "Repository not found" error
- Check the repository URL is correct: `git remote -v`
- Verify you have access to the repository
- Make sure the repository name matches exactly (case-sensitive)

### "Updates were rejected" error
- Someone else pushed changes. Pull first:
  ```bash
  git pull origin main
  ```
- Then try pushing again

### Update remote URL
If you need to change the repository URL:
```bash
git remote set-url origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
```

### Check current remote
```bash
git remote -v
```

## Quick Reference Commands

```bash
# Check status
git status

# Pull latest changes
git pull origin main

# Add all changes
git add .

# Commit
git commit -m "Your commit message"

# Push to GitHub
git push origin main

# View commit history
git log --oneline

# See what branch you're on
git branch
```

