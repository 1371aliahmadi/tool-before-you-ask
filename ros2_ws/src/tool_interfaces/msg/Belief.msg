# header.stamp is the time of the hand position this belief was made from
std_msgs/Header header
float64[4] p
bool moving
# part where the hand has arrived, -1 = not yet
int32 arrived
