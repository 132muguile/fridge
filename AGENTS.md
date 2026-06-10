# AGENTS.md

## Project Context

This project is a smart fridge inventory system.

The system uses camera images, object detection, before/after comparison, event judgment, inventory tracking, and manual review to manage fridge inventory.

The goal is not only to build a web page. The goal is to build a reliable end-to-end system that can:

* Capture fridge state before and after door events.
* Detect visible items in the fridge.
* Compare before_items and after_items.
* Infer inventory changes.
* Record events.
* Require manual review when confidence is low.
* Provide a clear HTTP/web dashboard for monitoring and correction.

## Core Principle

Inventory changes must be determined primarily from the difference between before_items and after_items.

Hand movement, hand trajectory, or door movement is only auxiliary evidence.

Do not implement logic where hand-in or hand-out directly means put_in or take_out.

## Required System Modules

The project should be organized around these modules:

1. Camera / Sensor Module

   * Captures images before and after fridge-door events.
   * Tracks camera status.
   * Handles capture failure safely.

2. Detection Module

   * Detects hands, carried objects, and fridge items.
   * Produces bounding boxes, labels, confidence scores, and timestamps.
   * Does not directly update inventory.

3. Event Judgment Module

   * Compares before_items and after_items.
   * Classifies events as take_out, put_in, organize, no_change, or uncertain.
   * Sends low-confidence events to manual review.

4. Inventory Module

   * Maintains current inventory state.
   * Updates inventory only after a reliable event judgment or manual confirmation.
   * Stores item name, category, quantity, grid/shelf position, confidence, and last_updated time.

5. Storage Module

   * Stores event records.
   * Stores before/after image paths.
   * Stores inventory state.
   * Uses SQLite unless the project already uses another database.

6. HTTP API Module

   * Exposes inventory, events, review, capture, and system status endpoints.
   * Does not contain heavy vision logic directly.

7. Web Dashboard Module

   * Displays current inventory.
   * Shows system status.
   * Provides event review workflow.
   * Shows before/after image comparison clearly.

## Event Logic

Use the following logic unless the existing project defines a better version.

### Removed Item

If before_items contains item A and after_items does not contain item A:

* classify as take_out_candidate.
* if confidence is high and before/after images are reliable, classify as take_out_confirmed.
* otherwise classify as uncertain and require review.

### Added Item

If before_items does not contain item A and after_items contains item A:

* classify as put_in_candidate.
* if confidence is high and baseline is reliable, classify as put_in_confirmed.
* otherwise classify as uncertain and require review.

### No Inventory Change

If before_items and after_items contain the same items with the same quantities:

* classify as no_change or organize.
* do not update inventory quantity.

### Unreliable Baseline

If before_items is missing, blurry, heavily occluded, or unreliable:

* do not automatically update inventory.
* create an uncertain event.
* require manual review.

### Low Confidence

If confidence is below the review threshold:

* do not automatically update inventory.
* send event to review queue.

## Event Types

Use these event types consistently:

* take_out_confirmed
* put_in_confirmed
* organize_confirmed
* no_change
* uncertain
* needs_review
* rejected

Avoid introducing duplicate event names unless necessary.

## API Contract

Use these endpoints unless the existing codebase already defines alternatives:

* GET /api/status
* GET /api/inventory
* GET /api/events
* GET /api/events/{id}
* POST /api/capture
* POST /api/events/{id}/confirm
* POST /api/events/{id}/reject
* POST /api/events/{id}/mark_uncertain
* POST /api/events/{id}/correct
* GET /api/settings
* POST /api/settings

Expected API responsibilities:

* /api/status returns camera, model, database, and service health.
* /api/inventory returns current inventory state.
* /api/events returns event history and review queue metadata.
* /api/events/{id} returns full event details including before/after image paths.
* /api/capture triggers manual capture only.
* /api/events/{id}/confirm updates inventory only after review confirmation.
* /api/events/{id}/reject marks an event as rejected and must not update inventory.
* /api/events/{id}/correct allows manual correction of item changes.

## Data Model Guidance

Event records should include:

* id
* timestamp
* event_type
* review_status
* before_image_path
* after_image_path
* before_items
* after_items
* detected_changes
* confidence
* system_judgment
* final_judgment
* notes

Inventory records should include:

* id
* item_name
* category
* quantity
* grid_position or shelf_position
* confidence
* status
* last_updated

Detected item records should include:

* label
* category
* bbox
* confidence
* image_id or event_id
* frame_timestamp

## Architecture Rules

Before modifying code:

* Inspect the existing project structure.
* Identify the backend, frontend, vision, storage, and API files.
* Reuse existing modules when possible.
* Do not rewrite unrelated code.
* Do not move files unless there is a clear reason.
* Do not introduce a new framework without explaining why.
* Keep detection logic separate from inventory update logic.
* Keep HTTP route handlers thin.
* Keep business logic in dedicated service/module files.
* Keep frontend API calls isolated in one file or module when possible.

## Development Workflow

For non-trivial tasks, follow this workflow:

1. Read project structure.
2. Identify relevant files.
3. Summarize the current implementation.
4. Propose a minimal implementation plan.
5. Modify only the necessary files.
6. Run or explain relevant tests.
7. Summarize what changed.
8. Mention remaining risks or TODOs.

If the task is small, make the minimal safe change directly.

## Testing and Validation

After backend changes:

* Run existing unit tests if available.
* Run build or compile commands if available.
* Check that API endpoints still return valid JSON.
* Verify that inventory updates do not occur for uncertain events.
* Verify that confirm/reject review actions behave correctly.

After frontend changes:

* Check that pages load.
* Check loading, empty, and error states.
* Check that API failures are visible to the user.
* Check that low-confidence events are visually distinct.
* Check that before/after images display correctly.

If no tests exist, add small tests for critical logic when practical.

Priority test targets:

* before_items vs after_items diff logic.
* uncertain event handling.
* manual confirm/reject behavior.
* inventory update rules.
* API response format.

## UI Requirements

The web dashboard should include:

1. Dashboard

   * Inventory summary.
   * Recent events.
   * Pending review count.
   * Camera status.
   * Model status.
   * Database/API status.

2. Inventory Page

   * Item name.
   * Category.
   * Quantity.
   * Grid or shelf position.
   * Confidence.
   * Last updated time.
   * Status badge.

3. Events Page

   * Timestamp.
   * Event type.
   * Confidence.
   * Review status.
   * Before/after thumbnails.
   * System judgment.

4. Review Page

   * Side-by-side before/after images.
   * Detected item changes.
   * Confidence indicators.
   * Confirm button.
   * Reject button.
   * Mark uncertain button.
   * Manual correction form.

5. Settings Page

   * Detection confidence threshold.
   * Review threshold.
   * Camera source.
   * Grid configuration.
   * API status.

UI design rules:

* Prioritize clarity over decoration.
* This is an internal tool, not a marketing page.
* Low-confidence and uncertain events must be visually obvious.
* Confirmed events and pending-review events must look different.
* The before/after comparison should be the visual center of the Review page.
* Avoid excessive gradients, glassmorphism, and decorative animations.
* Use consistent spacing, typography, and button hierarchy.

## Vision / Model Rules

Do not assume detection is always correct.

Detection output should preserve:

* label
* confidence
* bounding box
* image/frame reference
* timestamp

When changing vision-related code:

* Keep raw detection results available for debugging.
* Do not overwrite original images.
* Save annotated images separately if needed.
* Avoid coupling model inference directly to inventory update.
* Use thresholds from settings/config rather than hardcoding when possible.

## Safety and Reliability Rules

The system should prefer false review over false inventory update.

That means:

* If unsure, create needs_review.
* If confidence is low, create needs_review.
* If before image is unreliable, create needs_review.
* If after image is unreliable, create needs_review.
* If item identity is ambiguous, create needs_review.

Never silently update inventory when the event is uncertain.

## Forbidden Actions

Do not:

* Rewrite the whole project without being asked.
* Delete working code without explaining why.
* Change API names casually.
* Add unnecessary dependencies.
* Store large binary files in source directories.
* Hardcode local absolute paths.
* Mix detection, event judgment, and HTTP route logic into one large file.
* Treat hand movement alone as inventory change.
* Automatically update inventory from low-confidence events.
* Hide errors from the dashboard.

## Dependency Rules

Before adding a new dependency:

* Check whether the project already has an equivalent dependency.
* Prefer standard library or existing project dependencies.
* Explain why the new dependency is necessary.
* Avoid heavy frameworks for small tasks.

## Documentation Rules

When adding or changing major behavior:

* Update README or docs if present.
* Document new API endpoints.
* Document new config values.
* Add comments only for non-obvious logic.
* Do not add noisy comments that restate the code.

## Completion Criteria

A task is complete only when:

* The relevant code is implemented.
* The change respects the architecture rules.
* Critical behavior is tested or manually validated.
* The system does not auto-update inventory on uncertain events.
* The user-facing dashboard clearly shows review status.
* The final response explains what changed and what still needs attention.


使用的是鲁班猫1,rk3566,编译的时候 cmake --build build -j4