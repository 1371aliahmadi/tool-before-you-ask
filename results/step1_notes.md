# Step 1 notes
- First run used 8,000 training reaches. With a fixed order, GRU + order was worse at 25% than the order alone (81.2% against
  84.7%). Checked on separate validation data: the early signal is weak and the GRU was undertrained. Changed once, to 40,000
  training and 4,000 validation reaches, and drew NEW test reaches (seeds 30, 32, 33). Only this second run is reported.
- At 25% of the reach the joined belief still does not beat the order alone (see table). The motion says little that early.
- Before a change of mind nobody can know the final part, so accuracy in those reaches is low until the hand turns.
