# GitHub Repository Setup Guide

Follow these steps to publish this repository to GitHub.

## Option 1: Using GitHub CLI (gh)

If you have [GitHub CLI](https://cli.github.com/) installed:

```bash
# Navigate to repository
cd /Users/alexandrumihai/Documents/new_website/mangrove-analysis-repo

# Create GitHub repository and push
gh repo create mangrove-analysis --public --source=. --push

# Or for a private repository
gh repo create mangrove-analysis --private --source=. --push
```

## Option 2: Using GitHub Website

### Step 1: Create Repository on GitHub

1. Go to [https://github.com/new](https://github.com/new)
2. Repository name: `mangrove-analysis`
3. Description: `Satellite-based mangrove ecosystem monitoring using Google AlphaEarth embeddings`
4. Choose Public or Private
5. **DO NOT** initialize with README, .gitignore, or license (we already have these)
6. Click "Create repository"

### Step 2: Push Local Repository

GitHub will show you commands. Use these:

```bash
# Navigate to your repository
cd /Users/alexandrumihai/Documents/new_website/mangrove-analysis-repo

# Add GitHub as remote
git remote add origin https://github.com/alexandru-mihai-94/mangrove-analysis.git

# Push to GitHub
git branch -M main
git push -u origin main
```

## Option 3: Using SSH (if you have SSH keys set up)

```bash
cd /Users/alexandrumihai/Documents/new_website/mangrove-analysis-repo

# Add remote with SSH
git remote add origin git@github.com:alexandru-mihai-94/mangrove-analysis.git

# Push
git branch -M main
git push -u origin main
```

## Verify Upload

After pushing, visit:
```
https://github.com/alexandru-mihai-94/mangrove-analysis
```

You should see:
- ✅ README.md displayed on the main page
- ✅ All Python files visible
- ✅ examples/ and outputs/ directories
- ✅ requirements.txt and LICENSE

## Adding Topics (Tags)

On GitHub, click "⚙️ Settings" → "About" → Add topics:
- `satellite-imagery`
- `remote-sensing`
- `mangrove`
- `environmental-monitoring`
- `google-earth-engine`
- `temporal-analysis`
- `python`
- `geospatial`
- `conservation`
- `okinawa`

## Optional: Add Example Outputs

The HTML visualizations and large PNG files are gitignored. To share them:

### Option A: GitHub Releases

1. Create a release on GitHub
2. Attach example HTML files and PNG visualizations
3. Users can download examples separately

### Option B: Separate Data Repository

Create a second repository for example data:
```
mangrove-analysis-data/
├── example_data.csv (small sample)
├── example_regions.kml
└── example_outputs/
    ├── mangrove_comparison.png
    ├── mangrove_temporal_analysis.png
    └── mangrove_interactive_map.html
```

### Option C: Documentation Website

Use GitHub Pages to host interactive HTML maps:
1. Create `docs/` branch
2. Add HTML files
3. Enable GitHub Pages in repository settings

## Updating Repository

After making changes:

```bash
# Stage changes
git add .

# Commit with descriptive message
git commit -m "Add feature: XYZ"

# Push to GitHub
git push
```

## Repository Description

Use this for the GitHub repository description:

```
Satellite-based mangrove ecosystem monitoring using Google AlphaEarth embeddings for temporal change detection. Analyzes multi-spectral satellite imagery to track environmental changes in Okinawan mangrove ecosystems (2017-2023).
```

## Repository URL

Once created, update the README.md clone command:
```bash
git clone https://github.com/alexandru-mihai-94/mangrove-analysis.git
```

## Next Steps

1. ✅ Create GitHub repository
2. ✅ Push code
3. ⬜ Add topics/tags
4. ⬜ Add example visualizations (Release or separate repo)
5. ⬜ Update portfolio website with GitHub link
6. ⬜ Share with colleagues/on social media

---

**Created**: December 2025
**Author**: Alexandru Mihai
